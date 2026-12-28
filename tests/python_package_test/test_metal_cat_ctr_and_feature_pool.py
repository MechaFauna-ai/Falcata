# coding: utf-8
"""Comprehensive parity, fuzz, and edge-case tests for native Apple Metal CatCTRPool and FeaturePool."""

import ctypes
import pickle

import numpy as np
import pytest

import falcata as flc
from falcata.basic import (
    _C_API_DTYPE_FLOAT32,
    _C_API_DTYPE_FLOAT64,
    FalcataError,
    _has_metal_predictor,
    _safe_call,
)
from falcata.cat_ctr import _FLC_CAT_CTR_TRANSFORM_EX, CatCTRPool
from falcata.feature_pool import _FLC_FP_TRANSFORM_EX, FeaturePool

pytestmark = pytest.mark.skipif(not _has_metal_predictor(), reason="Apple Metal backend not available")


def _make_mixed_data(rng: np.random.Generator, nrow: int, n_num: int = 8, n_cat: int = 5):
    X_num = rng.standard_normal((nrow, n_num)).astype(np.float64) * 3.5
    # Add some binary indicator columns and missing values to trigger all FeaturePool v4 blocks
    X_bin = (rng.random((nrow, 3)) > 0.7).astype(np.float64)
    X_cat = np.column_stack(
        [
            rng.integers(0, 12, size=nrow),
            rng.integers(0, 40, size=nrow),
            rng.integers(0, 250, size=nrow),
            rng.integers(0, 7, size=nrow),
            rng.integers(0, 19, size=nrow),
        ][:n_cat]
    ).astype(np.float64)
    X = np.hstack([X_num, X_bin, X_cat])
    # Inject NaNs in numeric & categorical cols
    na_mask = rng.random(X.shape) < 0.03
    X[na_mask] = np.nan
    num_cols = list(range(n_num + 3))
    cat_cols = list(range(n_num + 3, n_num + 3 + n_cat))
    # Strong nonlinear target depending on interactions + cats + group-by
    signal = (
        0.9 * np.nan_to_num(X[:, 0]) * np.nan_to_num(X[:, 1])
        - 0.7 * np.nan_to_num(X[:, 2]) / (np.abs(np.nan_to_num(X[:, 3])) + 0.5)
        + 0.8 * (np.nan_to_num(X[:, cat_cols[0]]) % 4 == 0).astype(np.float64)
        + 0.6 * (np.nan_to_num(X[:, cat_cols[1]]) % 5 == 1).astype(np.float64)
        + 0.4 * np.nan_to_num(X[:, n_num])
        + 0.25 * rng.standard_normal(nrow)
    )
    y_reg = signal
    y_bin = (signal > np.median(signal)).astype(np.float64)
    return X, y_reg, y_bin, num_cols, cat_cols


@pytest.mark.parametrize("in_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("out_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("copy_orig", [True, False])
def test_metal_cat_ctr_transform_parity_dtypes(in_dtype, out_dtype, copy_orig):
    rng = np.random.default_rng(101)
    X_tr, _, y_tr, num_cols, cat_cols = _make_mixed_data(rng, 1200, n_num=6, n_cat=4)
    X_te, _, _, _, _ = _make_mixed_data(rng, 600, n_num=6, n_cat=4)
    X_te_cast = X_te.astype(in_dtype)

    pool = CatCTRPool(max_order=2, max_pairs=6, priors=(1.0, 10.0, 50.0), max_rsfc_specs=4, rsfc_min_gain=0.0, seed=7)
    pool.fit_transform(X_tr, y_tr, categorical_cols=cat_cols, numeric_cols=num_cols, copy_orig=True, dtype=np.float32)
    assert pool.is_fitted_
    assert pool.num_rsfc_specs_ >= 1

    cpu_out = pool.transform(X_te_cast, copy_orig=copy_orig, dtype=out_dtype, device="cpu")
    mtl_out = pool.transform(X_te_cast, copy_orig=copy_orig, dtype=out_dtype, device="metal")
    auto_out = pool.transform(X_te_cast, copy_orig=copy_orig, dtype=out_dtype, device="auto")

    assert mtl_out.dtype == out_dtype
    assert mtl_out.shape == cpu_out.shape
    np.testing.assert_allclose(mtl_out, cpu_out, rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(auto_out, cpu_out, rtol=1e-6, atol=1e-6, equal_nan=True)
    if copy_orig and in_dtype == out_dtype:
        # Raw copied columns must be bit-exact (including NaNs and full f64 precision).
        raw_cpu = cpu_out[:, : pool.num_raw_features_]
        raw_mtl = mtl_out[:, : pool.num_raw_features_]
        np.testing.assert_array_equal(np.isnan(raw_mtl), np.isnan(raw_cpu))
        fin = ~np.isnan(raw_cpu)
        np.testing.assert_array_equal(raw_mtl[fin], raw_cpu[fin])


@pytest.mark.parametrize("num_classes", [3, 12])
def test_metal_cat_ctr_multiclass_small_and_simd32(num_classes):
    # num_classes=3 with 1 prior -> feats_per_spec=4 (<8: small 2D kernel)
    # num_classes=12 with 2 priors -> feats_per_spec=25 (>=8: simd32 cooperative kernel)
    rng = np.random.default_rng(202 + num_classes)
    X_tr, _, _, _, cat_cols = _make_mixed_data(rng, 1500, n_num=4, n_cat=4)
    X_te, _, _, _, _ = _make_mixed_data(rng, 700, n_num=4, n_cat=4)
    y_tr = rng.integers(0, num_classes, size=len(X_tr)).astype(np.float64)
    priors = (5.0,) if num_classes == 3 else (2.0, 20.0)

    pool = CatCTRPool(max_order=2, max_pairs=4, priors=priors, seed=13)
    pool.fit_transform(X_tr, y_tr, categorical_cols=cat_cols, num_classes=num_classes, copy_orig=False)
    assert pool.is_fitted_
    assert pool.num_targets_ == num_classes

    cpu_out = pool.transform(X_te, copy_orig=True, dtype=np.float32, device="cpu")
    mtl_out = pool.transform(X_te, copy_orig=True, dtype=np.float32, device="metal")
    np.testing.assert_allclose(mtl_out, cpu_out, rtol=1e-6, atol=1e-6, equal_nan=True)


def test_metal_cat_ctr_edge_cases_and_fortran_order():
    rng = np.random.default_rng(303)
    nrow = 500
    # Include large integer category IDs > 2^24 in float64 to verify exact bit-level EncodeCatCode.
    big_ids = np.array([0.0, 1.0, 16777217.0, 16777218.0, 2147483646.0, -0.0], dtype=np.float64)
    X_tr = np.column_stack(
        [
            rng.choice(big_ids, size=nrow),
            rng.integers(0, 15, size=nrow).astype(np.float64),
            rng.standard_normal(nrow),
        ]
    )
    y_tr = (X_tr[:, 0] == 16777217.0).astype(np.float64)

    pool = CatCTRPool(max_order=2, priors=(1e-6, 10.0, 1e120), seed=5)
    pool.fit_transform(X_tr, y_tr, categorical_cols=[0, 1], copy_orig=True, dtype=np.float64)

    # Test edge values: NaN, +Inf, -Inf, -0.0, negative, 0.49999997, 0.5, >2147483646, exact big IDs
    X_te = np.array(
        [
            [16777217.0, 0.0, 1.5],
            [16777218.0, 1.0, -1.5],
            [2147483646.0, 2.0, 0.0],
            [2147483647.0, 3.0, np.nan],
            [-0.0, -1.0, np.inf],
            [0.49999997, np.nan, -np.inf],
            [0.5, 99999.0, 42.0],
            [np.nan, np.inf, -0.0],
        ],
        dtype=np.float64,
    )
    cpu_out = pool.transform(X_te, copy_orig=True, dtype=np.float64, device="cpu")
    mtl_out = pool.transform(X_te, copy_orig=True, dtype=np.float64, device="metal")
    np.testing.assert_allclose(mtl_out, cpu_out, rtol=1e-6, atol=1e-6, equal_nan=True)
    # 16777217 and 16777218 MUST remain distinct (different CTRs since y==1 iff col0==16777217)!
    assert mtl_out[0, 4] != mtl_out[1, 4]

    # Empty nrow=0 works on Metal, and invalid device_mode fails even for nrow=0.
    empty_out = pool.transform(np.empty((0, 3), dtype=np.float64), copy_orig=True, dtype=np.float32, device="metal")
    assert empty_out.shape == (0, pool.num_raw_features_ + pool.num_ctr_features_)
    with pytest.raises(FalcataError, match="device_mode"):
        _safe_call(
            _FLC_CAT_CTR_TRANSFORM_EX(
                pool._handle,
                ctypes.c_void_p(0),
                ctypes.c_int(_C_API_DTYPE_FLOAT64),
                ctypes.c_int64(0),
                ctypes.c_int32(3),
                ctypes.c_int(1),
                ctypes.c_int(1),
                ctypes.c_int(_C_API_DTYPE_FLOAT32),
                ctypes.c_void_p(0),
                ctypes.c_int(0),
                ctypes.c_int(99),
                ctypes.c_int(0),
            )
        )

    # Fortran-order (is_row_major=0) via direct C API
    X_f = np.asfortranarray(np.vstack([X_te] * 50), dtype=np.float64)
    out_cols = pool.num_raw_features_ + pool.num_ctr_features_
    out_cpu = np.empty((X_f.shape[0], out_cols), dtype=np.float32)
    out_mtl = np.empty((X_f.shape[0], out_cols), dtype=np.float32)
    for mode, buf in [(0, out_cpu), (2, out_mtl)]:
        _safe_call(
            _FLC_CAT_CTR_TRANSFORM_EX(
                pool._handle,
                ctypes.c_void_p(int(X_f.ctypes.data)),
                ctypes.c_int(_C_API_DTYPE_FLOAT64),
                ctypes.c_int64(X_f.shape[0]),
                ctypes.c_int32(X_f.shape[1]),
                ctypes.c_int(0),
                ctypes.c_int(1),
                ctypes.c_int(_C_API_DTYPE_FLOAT32),
                ctypes.c_void_p(int(buf.ctypes.data)),
                ctypes.c_int(0),
                ctypes.c_int(mode),
                ctypes.c_int(0),
            )
        )
    np.testing.assert_allclose(out_mtl, out_cpu, rtol=1e-6, atol=1e-6, equal_nan=True)


@pytest.mark.parametrize("in_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("out_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("copy_orig", [True, False])
def test_metal_feature_pool_all_blocks_parity(in_dtype, out_dtype, copy_orig):
    rng = np.random.default_rng(404)
    X_tr, y_tr, _, num_cols, cat_cols = _make_mixed_data(rng, 1600, n_num=8, n_cat=4)
    X_te, _, _, _, _ = _make_mixed_data(rng, 550, n_num=8, n_cat=4)
    # Include an all-NaN row to verify row-stats NaN handling
    X_te[0, :] = np.nan
    X_te_cast = X_te.astype(in_dtype)

    fp = FeaturePool(
        max_interactions=16,
        max_groupby_pairs=6,
        groupby_prior=5.0,
        min_interaction_gain=0.0,
        max_freq_cols=4,
        min_freq_cardinality=2,
        enable_row_stats=True,
        enable_low_card_int_groupby=True,
        svd_rank=8,
        svd_seed=17,
    )
    fp.fit_transform(X_tr, y_tr, numeric_cols=num_cols, categorical_cols=cat_cols, copy_orig=True, dtype=np.float32)
    assert fp.is_fitted_
    assert fp.num_interactions_ > 0
    assert fp.num_groupby_ > 0
    assert fp.num_freq_ > 0
    assert fp.num_row_stats_ > 0
    assert fp.svd_rank_ > 0

    cpu_out = fp.transform(X_te_cast, copy_orig=copy_orig, dtype=out_dtype, device="cpu")
    mtl_out = fp.transform(X_te_cast, copy_orig=copy_orig, dtype=out_dtype, device="metal")
    auto_out = fp.transform(X_te_cast, copy_orig=copy_orig, dtype=out_dtype, device="auto")

    assert mtl_out.dtype == out_dtype
    assert mtl_out.shape == cpu_out.shape
    np.testing.assert_allclose(mtl_out, cpu_out, rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(auto_out, cpu_out, rtol=1e-6, atol=1e-6, equal_nan=True)


def test_metal_feature_pool_large_fortran_and_edge_cases():
    # nrow=4500 in F-order triggers the fp_fused_row_nosvd + fp_svd_simd_only path!
    rng = np.random.default_rng(505)
    X_tr, y_tr, _, num_cols, cat_cols = _make_mixed_data(rng, 1200, n_num=8, n_cat=4)
    X_te, _, _, _, _ = _make_mixed_data(rng, 4500, n_num=8, n_cat=4)
    X_te[0, :] = np.nan
    X_te[1, :8] = [1e18, -1e18, 1e-12, 0.0, -0.0, np.inf, -np.inf, 1e6]
    X_f = np.asfortranarray(X_te, dtype=np.float64)

    fp = FeaturePool(
        max_interactions=12,
        max_groupby_pairs=5,
        min_interaction_gain=0.0,
        max_freq_cols=4,
        enable_row_stats=True,
        svd_rank=12,
    )
    fp.fit_transform(X_tr, y_tr, numeric_cols=num_cols, categorical_cols=cat_cols, copy_orig=True)
    assert fp.is_fitted_
    assert fp.svd_rank_ > 0

    out_cols = fp.num_input_features_ + fp.num_generated_features_
    out_cpu = np.empty((X_f.shape[0], out_cols), dtype=np.float32)
    out_mtl = np.empty((X_f.shape[0], out_cols), dtype=np.float32)
    for mode, buf in [(0, out_cpu), (2, out_mtl)]:
        _safe_call(
            _FLC_FP_TRANSFORM_EX(
                fp._handle,
                ctypes.c_void_p(int(X_f.ctypes.data)),
                ctypes.c_int(_C_API_DTYPE_FLOAT64),
                ctypes.c_int64(X_f.shape[0]),
                ctypes.c_int32(X_f.shape[1]),
                ctypes.c_int(0),
                ctypes.c_int(1),
                ctypes.c_int(_C_API_DTYPE_FLOAT32),
                ctypes.c_void_p(int(buf.ctypes.data)),
                ctypes.c_int64(buf.size),
                ctypes.c_int(0),
                ctypes.c_int(mode),
                ctypes.c_int(0),
            )
        )
    np.testing.assert_allclose(out_mtl, out_cpu, rtol=1e-6, atol=1e-6, equal_nan=True)

    # Empty nrow=0 and invalid device_mode=99
    empty_out = fp.transform(np.empty((0, X_tr.shape[1]), dtype=np.float32), device="metal")
    assert empty_out.shape == (0, out_cols)
    with pytest.raises(FalcataError, match="device_mode"):
        _safe_call(
            _FLC_FP_TRANSFORM_EX(
                fp._handle,
                ctypes.c_void_p(0),
                ctypes.c_int(_C_API_DTYPE_FLOAT32),
                ctypes.c_int64(0),
                ctypes.c_int32(X_tr.shape[1]),
                ctypes.c_int(1),
                ctypes.c_int(1),
                ctypes.c_int(_C_API_DTYPE_FLOAT32),
                ctypes.c_void_p(0),
                ctypes.c_int64(0),
                ctypes.c_int(0),
                ctypes.c_int(99),
                ctypes.c_int(0),
            )
        )


def test_metal_cat_ctr_and_feature_pool_fuzz():
    for seed in range(6):
        rng = np.random.default_rng(1000 + seed)
        nrow_tr = int(rng.integers(400, 900))
        nrow_te = int(rng.integers(1, 700))
        n_num = int(rng.integers(4, 10))
        n_cat = int(rng.integers(2, 5))
        X_tr, y_reg, y_bin, num_cols, cat_cols = _make_mixed_data(rng, nrow_tr, n_num=n_num, n_cat=n_cat)
        X_te, _, _, _, _ = _make_mixed_data(rng, nrow_te, n_num=n_num, n_cat=n_cat)
        in_dtype = np.float32 if (seed % 2 == 0) else np.float64
        out_dtype = np.float64 if (seed % 3 == 0) else np.float32
        copy_orig = seed % 2 == 0
        y = y_bin if (seed % 2 == 0) else y_reg

        ctr = CatCTRPool(
            max_order=2,
            max_pairs=4,
            priors=(1.0, 15.0),
            max_rsfc_specs=2 if seed % 2 == 0 else 0,
            rsfc_min_gain=0.0,
            seed=seed,
        )
        X_ctr_tr = ctr.fit_transform(X_tr, y, categorical_cols=cat_cols, numeric_cols=num_cols, copy_orig=True)
        cpu_ctr = ctr.transform(X_te.astype(in_dtype), copy_orig=copy_orig, dtype=out_dtype, device="cpu")
        mtl_ctr = ctr.transform(X_te.astype(in_dtype), copy_orig=copy_orig, dtype=out_dtype, device="metal")
        np.testing.assert_allclose(mtl_ctr, cpu_ctr, rtol=1e-6, atol=1e-6, equal_nan=True)

        fp = FeaturePool(
            max_interactions=8,
            max_groupby_pairs=4,
            min_interaction_gain=0.0,
            max_freq_cols=3,
            enable_row_stats=(seed % 2 == 0),
            svd_rank=6 if seed % 2 == 1 else 0,
            svd_seed=seed + 1,
        )
        fp.fit_transform(X_ctr_tr, y, numeric_cols=num_cols, categorical_cols=cat_cols, copy_orig=True)
        if fp.is_fitted_:
            X_ctr_te = ctr.transform(X_te, copy_orig=True, dtype=in_dtype, device="metal")
            cpu_fp = fp.transform(X_ctr_te, copy_orig=copy_orig, dtype=out_dtype, device="cpu")
            mtl_fp = fp.transform(X_ctr_te, copy_orig=copy_orig, dtype=out_dtype, device="metal")
            np.testing.assert_allclose(mtl_fp, cpu_fp, rtol=1e-6, atol=1e-6, equal_nan=True)


@pytest.mark.parametrize("embed_mode", ["ctr_only", "fp_only", "ctr_and_fp"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_metal_booster_embedded_pools_end_to_end(embed_mode, dtype):
    rng = np.random.default_rng(707)
    X_tr, _, y_tr, num_cols, cat_cols = _make_mixed_data(rng, 1200, n_num=6, n_cat=4)
    X_te, _, _, _, _ = _make_mixed_data(rng, 600, n_num=6, n_cat=4)
    X_te_c = np.ascontiguousarray(X_te, dtype=dtype)
    X_te_f = np.asfortranarray(X_te, dtype=dtype)

    ctr = None
    fp = None
    X_aug = X_tr
    if embed_mode in ("ctr_only", "ctr_and_fp"):
        ctr = CatCTRPool(max_order=2, max_pairs=4, priors=(1.0, 10.0), max_rsfc_specs=2, rsfc_min_gain=0.0, seed=3)
        X_aug = ctr.fit_transform(X_aug, y_tr, categorical_cols=cat_cols, numeric_cols=num_cols, copy_orig=True)
    if embed_mode in ("fp_only", "ctr_and_fp"):
        fp = FeaturePool(
            max_interactions=10,
            max_groupby_pairs=4,
            min_interaction_gain=0.0,
            max_freq_cols=3,
            enable_row_stats=True,
            svd_rank=6,
            svd_seed=9,
        )
        X_aug = fp.fit_transform(X_aug, y_tr, numeric_cols=num_cols, categorical_cols=cat_cols, copy_orig=True)

    ds = flc.Dataset(X_aug, label=y_tr)
    bst = flc.train(
        {"objective": "binary", "num_leaves": 15, "learning_rate": 0.1, "verbosity": -1, "seed": 11},
        ds,
        num_boost_round=20,
    )
    # Attach pools in reverse execution order: FeaturePool -> CatCTRPool.
    if fp is not None:
        bst.set_feature_pool(fp)
    if ctr is not None:
        bst.set_cat_ctr_pool(ctr)

    for arr in (X_te_c, X_te_f):
        for raw_score in (False, True):
            cpu_pred = bst.predict(arr, raw_score=raw_score, device="cpu")
            mtl_pred = bst.predict(arr, raw_score=raw_score, device="metal")
            np.testing.assert_allclose(mtl_pred, cpu_pred, rtol=1e-5, atol=1e-5)
        cpu_leaf = bst.predict(arr, pred_leaf=True, device="cpu")
        mtl_leaf = bst.predict(arr, pred_leaf=True, device="metal")
        np.testing.assert_array_equal(mtl_leaf, cpu_leaf)


def test_metal_cat_ctr_and_feature_pool_high_precision_and_portability():
    """Verify 48-bit double-float precision on large offsets/targets, nextafter(0.5, 0), and pickle portability."""
    # 1) Signed high-offset CatCTR smoothing cancellation (-1e8, 3e8+2, prior=1 -> gp=1e8+1 -> 0.5)
    ctr_cancel = CatCTRPool(max_order=1, priors=(1.0,))
    X_c = np.array([[0.0], [1.0]], dtype=np.float32)
    y_c = np.array([-100000000.0, 300000002.0], dtype=np.float64)
    ctr_cancel.fit_transform(X_c, y_c, categorical_cols=[0], copy_orig=False)
    np.testing.assert_allclose(
        ctr_cancel.transform(X_c, copy_orig=False, device="metal"),
        ctr_cancel.transform(X_c, copy_orig=False, device="cpu"),
        rtol=1e-6,
        atol=1e-6,
    )

    # 2) Weighted small count (0.0001) log1p + nextafter(0.5, 0.0) rounding boundary
    ctr_w = CatCTRPool(max_order=1, priors=(1.0,))
    ctr_w.fit_transform(X_c, np.array([0.0, 1.0]), sample_weight=np.array([0.0001, 1.0]), categorical_cols=[0])
    X_edge = np.array([[0.0], [np.nextafter(0.5, 0.0)], [0.5], [1.0]], dtype=np.float64)
    np.testing.assert_allclose(
        ctr_w.transform(X_edge, copy_orig=False, dtype=np.float32, device="metal"),
        ctr_w.transform(X_edge, copy_orig=False, dtype=np.float32, device="cpu"),
        rtol=1e-6,
        atol=1e-6,
    )

    # 3) Large-offset columns (1e8 + {0, 8} and 1.7e9 timestamps) in FeaturePool (group-by + row_stats)
    rng = np.random.default_rng(909)
    n = 400
    base_1e8 = np.where((np.arange(n) % 2) == 0, 100000000.0, 100000008.0).astype(np.float32)
    X_off = np.column_stack(
        [
            base_1e8,
            base_1e8 + np.float32(16.0),
            (1.7e9 + rng.standard_normal(n) * 100.0).astype(np.float32),
            (1e6 + rng.standard_normal(n) * 2.0).astype(np.float32),
            (1e6 + rng.standard_normal(n) * 2.0 + 0.5).astype(np.float32),
            (1e6 + rng.standard_normal(n) * 2.0 - 0.5).astype(np.float32),
            (np.arange(n) % 3).astype(np.float32),
        ]
    )
    y_off = ((np.arange(n) % 2) == 0).astype(np.float64)
    fp_off = FeaturePool(
        max_interactions=6,
        max_groupby_pairs=3,
        min_interaction_gain=0.0,
        enable_row_stats=True,
    )
    fp_off.fit_transform(X_off, y_off, numeric_cols=[0, 1, 2, 3, 4, 5], categorical_cols=[6], copy_orig=True)
    assert fp_off.is_fitted_
    np.testing.assert_allclose(
        fp_off.transform(X_off, copy_orig=False, dtype=np.float32, device="metal"),
        fp_off.transform(X_off, copy_orig=False, dtype=np.float32, device="cpu"),
        rtol=1e-5,
        atol=1e-5,
        equal_nan=True,
    )

    # 4) Pickle portability: a pool saved with device="cuda" transforms cleanly with default device=None
    ctr_w.device = "cuda"
    restored = pickle.loads(pickle.dumps(ctr_w))
    assert restored.device == "cuda"
    out_portable = restored.transform(X_c, copy_orig=False)
    np.testing.assert_allclose(out_portable, ctr_w.transform(X_c, copy_orig=False, device="cpu"), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("embed_mode", ["ctr_only", "fp_only", "ctr_and_fp"])
@pytest.mark.parametrize("deterministic", [False, True])
def test_metal_booster_embedded_device_path_no_zero_threshold(embed_mode, deterministic):
    """Guarantee PredictWithEmbeddedPoolsMetal executes on device (zero kZeroThreshold splits) with exact parity."""
    rng = np.random.default_rng(1234)
    n_tr, n_te = 1000, 400
    # Strictly positive shifted features so no tree splits at 0.0 (NeedsZeroThresholdSanitize() == False).
    X_tr = np.column_stack(
        [
            rng.uniform(10.0, 20.0, size=(n_tr, 6)),
            rng.integers(1, 15, size=(n_tr, 3)).astype(np.float64),
        ]
    )
    X_te = np.column_stack(
        [
            rng.uniform(10.0, 20.0, size=(n_te, 6)),
            rng.integers(1, 15, size=(n_te, 3)).astype(np.float64),
        ]
    ).astype(np.float32)
    num_cols = list(range(6))
    cat_cols = [6, 7, 8]
    y_tr = (
        (X_tr[:, 0] - 15.0) * (X_tr[:, 1] - 15.0)
        + 2.0 * (X_tr[:, 6] % 3 == 0).astype(np.float64)
        + 0.2 * rng.standard_normal(n_tr)
        > 0.0
    ).astype(np.float64)

    ctr = None
    fp = None
    X_aug = X_tr
    if embed_mode in ("ctr_only", "ctr_and_fp"):
        ctr = CatCTRPool(max_order=2, max_pairs=3, priors=(2.0, 10.0), seed=5)
        X_aug = ctr.fit_transform(X_aug, y_tr, categorical_cols=cat_cols, copy_orig=True)
    if embed_mode in ("fp_only", "ctr_and_fp"):
        fp = FeaturePool(
            max_interactions=6,
            max_groupby_pairs=3,
            min_interaction_gain=0.0,
            max_freq_cols=2,
            enable_row_stats=False,
        )
        X_aug = fp.fit_transform(X_aug, y_tr, numeric_cols=num_cols, categorical_cols=cat_cols, copy_orig=True)

    ds = flc.Dataset(X_aug, label=y_tr)
    bst = flc.train(
        {"objective": "binary", "num_leaves": 15, "learning_rate": 0.1, "verbosity": -1, "seed": 21},
        ds,
        num_boost_round=15,
    )
    if fp is not None:
        bst.set_feature_pool(fp)
    if ctr is not None:
        bst.set_cat_ctr_pool(ctr)

    # Confirm zero splits at 0.0 so NeedsZeroThresholdSanitize() is False and PredictWithEmbeddedPoolsMetal runs.
    def _has_zero_split(node):
        if "threshold" in node:
            if node["threshold"] == 0.0:
                return True
            return _has_zero_split(node["left_child"]) or _has_zero_split(node["right_child"])
        return False

    model_dump = bst.dump_model()
    assert not any(_has_zero_split(t["tree_structure"]) for t in model_dump["tree_info"])

    cpu_pred = bst.predict(X_te, device="cpu", deterministic=deterministic)
    mtl_pred = bst.predict(X_te, device="metal", deterministic=deterministic)
    np.testing.assert_allclose(mtl_pred, cpu_pred, rtol=1e-6, atol=1e-6)

    # Verify start_iteration past end of model still matches CPU cleanly (stats forwarded through PredictMTLBuffer).
    cpu_zero = bst.predict(X_te, start_iteration=100, device="cpu")
    mtl_zero = bst.predict(X_te, start_iteration=100, device="metal")
    np.testing.assert_allclose(mtl_zero, cpu_zero, rtol=1e-6, atol=1e-6)
