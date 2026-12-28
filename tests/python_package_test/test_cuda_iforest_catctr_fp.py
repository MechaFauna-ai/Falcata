# coding: utf-8
"""CUDA end-to-end tests for Issue #1238 Part 4:
1. IsolationForest CUDA max_samples > 1024 (axis_aligned & sparse_oblique)
2. CatCTRPool CUDA fit with fold_ids, RSFC specs, and max_order=0 (scalar & multiclass)
3. FeaturePool CUDA fit (v2/v3/v4, interactions, group-by, freq, row stats, SVD, Booster embedding)
"""

import os

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK") != "cuda",
    reason="CUDA tests require TASK=cuda",
)


@pytest.mark.parametrize("split_axis", ["axis_aligned", "sparse_oblique"])
@pytest.mark.parametrize("max_samples", [2048, 4096, 8192])
def test_isolation_forest_cuda_large_max_samples_parity(split_axis, max_samples):
    rng = np.random.default_rng(1238 + max_samples)
    n_in = max_samples + 400
    n_out = 100
    X_in = rng.normal(0.0, 1.0, size=(n_in, 8)).astype(np.float32)
    X_out = rng.uniform(-7.0, 7.0, size=(n_out, 8)).astype(np.float32)
    X_out[np.abs(X_out) < 3.5] = 5.0
    X = np.vstack([X_in, X_out])

    m_cpu = flc.IsolationForest(
        n_estimators=20,
        max_samples=max_samples,
        split_axis=split_axis,
        device_type="cpu",
        seed=42,
    ).fit(X)
    m_gpu = flc.IsolationForest(
        n_estimators=20,
        max_samples=max_samples,
        split_axis=split_axis,
        device_type="cuda",
        seed=42,
    ).fit(X)

    s_cpu = m_cpu.score_anomaly(X[:500])
    s_gpu = m_gpu.score_anomaly(X[:500])
    np.testing.assert_allclose(s_gpu, s_cpu, atol=1e-11, rtol=1e-11)
    assert np.mean(m_gpu.score_anomaly(X_out)) > np.mean(m_gpu.score_anomaly(X_in[:500])) + 0.1


@pytest.mark.parametrize(
    ("max_order", "max_rsfc", "use_folds", "num_classes"),
    [
        (2, 0, True, 1),
        (2, 0, True, 4),
        (2, 4, False, 1),
        (2, 4, True, 1),
        (2, 4, True, 4),
        (0, 4, False, 1),
        (0, 4, True, 1),
        (0, 4, False, 4),
    ],
)
def test_cat_ctr_cuda_fit_fold_ids_rsfc_max_order_zero(max_order, max_rsfc, use_folds, num_classes):
    rng = np.random.default_rng(12380 + max_order * 10 + max_rsfc + num_classes)
    nrow = 1000
    X = np.empty((nrow, 6), dtype=np.float64)
    X[:, 0] = rng.integers(0, 4, size=nrow)
    X[:, 1] = rng.integers(0, 4, size=nrow)
    X[:, 2] = rng.integers(0, 3, size=nrow)
    X[:, 3] = rng.normal(0.0, 1.0, size=nrow)
    X[:, 4] = rng.normal(0.0, 1.0, size=nrow)
    X[:, 5] = rng.integers(0, 5, size=nrow)
    X[rng.random(X.shape) < 0.03] = np.nan

    c0 = np.nan_to_num(X[:, 0], nan=0.0).astype(int)
    c1 = np.nan_to_num(X[:, 1], nan=0.0).astype(int)
    b3 = (np.nan_to_num(X[:, 3], nan=0.0) > 0.0).astype(int)
    if num_classes == 1:
        y = (((c0 & 1) ^ (c1 & 1) ^ b3) & 1).astype(np.float64)
    else:
        y = ((c0 + 2 * c1 + b3) % num_classes).astype(np.float64)

    fids = rng.integers(0, 5, size=nrow, dtype=np.uint8) if use_folds else None
    w = rng.uniform(0.2, 3.0, size=nrow)

    p_cpu = flc.CatCTRPool(max_order=max_order, max_rsfc_specs=max_rsfc, rsfc_min_gain=0.005, seed=7, device="cpu")
    p_gpu = flc.CatCTRPool(max_order=max_order, max_rsfc_specs=max_rsfc, rsfc_min_gain=0.005, seed=7, device="cuda")
    out_cpu = p_cpu.fit_transform(
        X,
        y,
        categorical_cols=[0, 1, 2],
        numeric_cols=[3, 4, 5],
        sample_weight=w,
        fold_ids=fids,
        num_classes=num_classes,
        dtype=np.float64,
    )
    out_gpu = p_gpu.fit_transform(
        X,
        y,
        categorical_cols=[0, 1, 2],
        numeric_cols=[3, 4, 5],
        sample_weight=w,
        fold_ids=fids,
        num_classes=num_classes,
        dtype=np.float64,
    )
    assert out_cpu.shape == out_gpu.shape
    assert p_cpu.num_rsfc_specs_ == p_gpu.num_rsfc_specs_
    if max_rsfc > 0:
        assert p_gpu.num_rsfc_specs_ > 0
    np.testing.assert_allclose(out_gpu, out_cpu, atol=1e-6, rtol=1e-6, equal_nan=True)

    # Serialization roundtrip + transform parity
    rt = flc.CatCTRPool.from_string(p_gpu.to_string())
    np.testing.assert_allclose(
        rt.transform(X[:100], dtype=np.float64),
        p_cpu.transform(X[:100], dtype=np.float64),
        atol=1e-5,
        rtol=1e-5,
        equal_nan=True,
    )


@pytest.mark.parametrize(
    ("use_folds", "num_classes", "svd_rank"),
    [
        (False, 1, 0),
        (True, 1, 4),
        (True, 4, 0),
    ],
)
def test_feature_pool_cuda_fit_parity_and_booster_embed(use_folds, num_classes, svd_rank):
    rng = np.random.default_rng(12381 + num_classes + svd_rank)
    nrow = 900
    n_cat = 2
    n_bin = 7
    n_cont = 18  # > 16 triggers 2-stage outer + core interaction screening
    ncol = n_cat + n_bin + n_cont
    X = np.empty((nrow, ncol), dtype=np.float64)
    X[:, 0] = rng.integers(0, 6, size=nrow)
    X[:, 1] = rng.integers(0, 8, size=nrow)
    for j in range(n_bin):
        X[:, n_cat + j] = rng.integers(0, 2, size=nrow)
    for j in range(n_cont):
        col = rng.normal(0.0, 1.0, size=nrow)
        if j == 0:
            col += X[:, 0] * 2.0
        if j == n_cont - 1:
            col = rng.integers(0, 5, size=nrow)
        X[:, n_cat + n_bin + j] = col
    X[rng.random(X.shape) < 0.02] = np.nan

    a = np.nan_to_num(X[:, n_cat + n_bin], nan=0.0)
    b = np.nan_to_num(X[:, n_cat + n_bin + 1], nan=0.0)
    if num_classes == 1:
        y = (2.0 * a * b + 1.2 * (a - b) + rng.normal(0.0, 0.2, size=nrow)).astype(np.float64)
    else:
        y = np.clip(np.floor((a * b + 3.0) * 0.6), 0, num_classes - 1).astype(np.float64)

    fids = rng.integers(0, 4, size=nrow, dtype=np.uint8) if use_folds else None
    cat_cols = [0, 1]
    num_cols = list(range(2, ncol))

    fp_cpu = flc.FeaturePool(
        max_interactions=8,
        max_groupby_pairs=4,
        max_freq_cols=2,
        enable_row_stats=1,
        enable_low_card_int_groupby=True,
        svd_rank=svd_rank,
        svd_max_terms=256,
        device="cpu",
    )
    fp_gpu = flc.FeaturePool(
        max_interactions=8,
        max_groupby_pairs=4,
        max_freq_cols=2,
        enable_row_stats=1,
        enable_low_card_int_groupby=True,
        svd_rank=svd_rank,
        svd_max_terms=256,
        device="cuda",
    )
    out_cpu = fp_cpu.fit_transform(
        X,
        y,
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        num_classes=num_classes,
        fold_ids=fids,
        dtype=np.float32,
    )
    out_gpu = fp_gpu.fit_transform(
        X,
        y,
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        num_classes=num_classes,
        fold_ids=fids,
        dtype=np.float32,
    )
    assert fp_cpu.is_fitted_
    assert fp_gpu.is_fitted_
    assert out_cpu.shape == out_gpu.shape
    np.testing.assert_allclose(out_gpu, out_cpu, atol=1e-4, rtol=1e-4, equal_nan=True)

    # Serialization roundtrip + transform parity
    rt = flc.FeaturePool.from_string(fp_gpu.to_string())
    np.testing.assert_allclose(
        rt.transform(X[:100], dtype=np.float32),
        fp_cpu.transform(X[:100], dtype=np.float32),
        atol=1e-4,
        rtol=1e-4,
        equal_nan=True,
    )

    # Auto device resolves to CUDA on GPU host and matches CPU
    fp_auto = flc.FeaturePool(
        max_interactions=8,
        max_groupby_pairs=4,
        max_freq_cols=2,
        enable_row_stats=1,
        enable_low_card_int_groupby=True,
        svd_rank=svd_rank,
        svd_max_terms=256,
        device="auto",
    )
    out_auto = fp_auto.fit_transform(
        X,
        y,
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        num_classes=num_classes,
        fold_ids=fids,
        dtype=np.float32,
    )
    np.testing.assert_allclose(out_auto, out_cpu, atol=1e-4, rtol=1e-4, equal_nan=True)

    # Embed GPU-fitted FeaturePool into a Booster and verify raw-feature predict parity vs CPU
    params = {
        "objective": "regression" if num_classes == 1 else "multiclass",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "verbosity": -1,
        "seed": 42,
        "deterministic": True,
        "num_threads": 1,
    }
    if num_classes > 1:
        params["num_class"] = num_classes
    b_cpu = flc.train(params, flc.Dataset(out_cpu, label=y), num_boost_round=5)
    b_gpu = flc.train(params, flc.Dataset(out_gpu, label=y), num_boost_round=5)
    b_cpu.set_feature_pool(fp_cpu)
    b_gpu.set_feature_pool(fp_gpu)
    pred_cpu = b_cpu.predict(X[:100])
    pred_gpu = b_gpu.predict(X[:100])
    np.testing.assert_allclose(pred_gpu, pred_cpu, atol=1e-4, rtol=1e-4)
