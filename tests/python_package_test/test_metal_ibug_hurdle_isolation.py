# coding: utf-8
"""Metal GPU parity and fuzz tests for IBUG, signed hurdle reconciliation, and large-max_samples IsolationForest."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _LIB, _has_metal_predictor, _safe_call
from falcata.hurdle import reconcile_hurdle

pytestmark = pytest.mark.skipif(
    not _has_metal_predictor(),
    reason="Apple Silicon Metal backend is not available in this build/host",
)


@pytest.mark.parametrize("affinity", ["count", "normalized"])
@pytest.mark.parametrize("weighted", [True, False])
def test_metal_ibug_bit_exact_parity_and_calibrate(affinity: str, weighted: bool) -> None:
    """IBUGRegressor on Metal matches CPU bit-for-bit on neighbor moments, intervals, and calibration."""
    rng = np.random.default_rng(101)
    X = rng.standard_normal((1600, 12)).astype(np.float32)
    y = (
        1.6 * X[:, 0] - 0.8 * X[:, 1] ** 2 + 0.5 * X[:, 2] + rng.normal(0, 0.25 + 0.35 * np.abs(X[:, 0]), 1600)
    ).astype(np.float64)
    bst = flc.train(
        {"objective": "regression", "device_type": "cpu", "num_leaves": 15, "verbose": -1, "seed": 7},
        flc.Dataset(X[:1000], label=y[:1000]),
        num_boost_round=40,
    )

    # use_point_preds=False exercises pure IBUG neighbor mean + var (100% bit-exact vs CPU)
    ib_c = flc.IBUGRegressor(bst, k=25, affinity=affinity, weighted=weighted, use_point_preds=False, device="cpu").fit(
        X[:1000], y[:1000]
    )
    ib_m = flc.IBUGRegressor(
        bst, k=25, affinity=affinity, weighted=weighted, use_point_preds=False, device="metal"
    ).fit(X[:1000], y[:1000])
    ib_a = flc.IBUGRegressor(bst, k=25, affinity=affinity, weighted=weighted, use_point_preds=False, device="auto").fit(
        X[:1000], y[:1000]
    )

    mc, vc = ib_c.predict(X[1200:], return_var=True)
    mm, vm = ib_m.predict(X[1200:], return_var=True)
    ma, va = ib_a.predict(X[1200:], return_var=True)
    np.testing.assert_allclose(mm, mc, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(vm, vc, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(ma, mm)
    np.testing.assert_array_equal(va, vm)

    for method in ("gaussian", "empirical"):
        ic = ib_c.predict_interval(X[1200:], alpha=0.1, method=method)
        im = ib_m.predict_interval(X[1200:], alpha=0.1, method=method)
        for arr_c, arr_m in zip(ic, im, strict=True):
            if method == "empirical":
                np.testing.assert_array_equal(arr_m, arr_c)
            else:
                np.testing.assert_allclose(arr_m, arr_c, rtol=1e-13, atol=1e-13)

    ib_c.calibrate(X[1000:1200], y[1000:1200], k_grid=[10, 20, 40])
    ib_m.calibrate(X[1000:1200], y[1000:1200], k_grid=[10, 20, 40])
    assert ib_m.k == ib_c.k
    assert ib_m.gamma == pytest.approx(ib_c.gamma, rel=1e-12, abs=1e-12)
    assert ib_m.delta == pytest.approx(ib_c.delta, rel=1e-12, abs=1e-12)
    assert ib_m.best_val_nll_ == pytest.approx(ib_c.best_val_nll_, rel=1e-12, abs=1e-12)

    # Empty query batch
    empty_m, empty_v = ib_m.predict(X[:0], return_var=True)
    assert empty_m.shape == (0,)
    assert empty_v.shape == (0,)


def test_metal_ibug_multipass_radix_and_chunked_queries() -> None:
    """Exercise >= 256 trees (multi-pass count radix) and > 512 queries (multi-chunk batching) on Metal."""
    rng = np.random.default_rng(404)
    n_train, n_trees, n_test, k = 300, 300, 600, 15
    tr_leaves = rng.integers(0, 16, size=(n_train, n_trees), dtype=np.int32)
    te_leaves = rng.integers(0, 16, size=(n_test, n_trees), dtype=np.int32)
    y = rng.standard_normal(n_train).astype(np.float64)

    h = ctypes.c_void_p()
    _safe_call(
        _LIB.FLC_IBUGCreate(
            tr_leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(n_train),
            ctypes.c_int32(n_trees),
            ctypes.byref(h),
        )
    )
    try:
        for aff in (0, 1):
            mc, vc = np.empty(n_test), np.empty(n_test)
            mm, vm = np.empty(n_test), np.empty(n_test)
            ma, va = np.empty(n_test), np.empty(n_test)
            _safe_call(
                _LIB.FLC_IBUGPredictEx(
                    h,
                    te_leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    None,
                    ctypes.c_int32(n_test),
                    ctypes.c_int32(n_trees),
                    ctypes.c_int32(k),
                    ctypes.c_int32(aff),
                    ctypes.c_int32(1),
                    ctypes.c_double(1.0),
                    ctypes.c_double(0.0),
                    ctypes.c_double(0.1),
                    ctypes.c_int32(0),
                    ctypes.c_int32(0),
                    ctypes.c_int32(0),
                    mc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    vc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    None,
                    None,
                    None,
                    None,
                )
            )
            _safe_call(
                _LIB.FLC_IBUGPredictEx(
                    h,
                    te_leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    None,
                    ctypes.c_int32(n_test),
                    ctypes.c_int32(n_trees),
                    ctypes.c_int32(k),
                    ctypes.c_int32(aff),
                    ctypes.c_int32(1),
                    ctypes.c_double(1.0),
                    ctypes.c_double(0.0),
                    ctypes.c_double(0.1),
                    ctypes.c_int32(0),
                    ctypes.c_int32(2),
                    ctypes.c_int32(0),
                    mm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    vm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    None,
                    None,
                    None,
                    None,
                )
            )
            _safe_call(
                _LIB.FLC_IBUGPredictEx(
                    h,
                    te_leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    None,
                    ctypes.c_int32(n_test),
                    ctypes.c_int32(n_trees),
                    ctypes.c_int32(k),
                    ctypes.c_int32(aff),
                    ctypes.c_int32(1),
                    ctypes.c_double(1.0),
                    ctypes.c_double(0.0),
                    ctypes.c_double(0.1),
                    ctypes.c_int32(0),
                    ctypes.c_int32(-1),
                    ctypes.c_int32(0),
                    ma.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    va.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    None,
                    None,
                    None,
                    None,
                )
            )
            np.testing.assert_allclose(mm, mc, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(vm, vc, rtol=1e-13, atol=1e-13)
            np.testing.assert_array_equal(ma, mm)
            np.testing.assert_array_equal(va, vm)
    finally:
        _safe_call(_LIB.FLC_IBUGFree(h))


def test_metal_ibug_fuzz_sparse_leaves_and_ties() -> None:
    """Fuzz FLC_IBUGPredictEx on Metal with sparse leaf IDs, unseen test leaves, and heavy tie-breaking."""
    rng = np.random.default_rng(2026)
    for n_train, n_trees, n_test, k in ((17, 5, 11, 5), (513, 32, 65, 29), (2000, 50, 40, 1)):
        # Sparse non-contiguous leaf IDs (forces binary-search branch on GPU)
        tr_leaves = (rng.integers(0, 12, size=(n_train, n_trees), dtype=np.int32) * 3) + 1
        te_leaves = (rng.integers(0, 14, size=(n_test, n_trees), dtype=np.int32) * 3) + 1
        te_leaves[0, :] = 999  # completely unseen leaves -> all-zero affinity tie-breaking
        y = rng.standard_normal(n_train).astype(np.float64)

        h = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_IBUGCreate(
                tr_leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int32(n_train),
                ctypes.c_int32(n_trees),
                ctypes.byref(h),
            )
        )
        try:
            for aff in (0, 1):
                mc, vc = np.empty(n_test), np.empty(n_test)
                mm, vm = np.empty(n_test), np.empty(n_test)
                _safe_call(
                    _LIB.FLC_IBUGPredictEx(
                        h,
                        te_leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        None,
                        ctypes.c_int32(n_test),
                        ctypes.c_int32(n_trees),
                        ctypes.c_int32(k),
                        ctypes.c_int32(aff),
                        ctypes.c_int32(1),
                        ctypes.c_double(1.2),
                        ctypes.c_double(0.05),
                        ctypes.c_double(0.1),
                        ctypes.c_int32(0),
                        ctypes.c_int32(0),
                        ctypes.c_int32(0),
                        mc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        vc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        None,
                        None,
                        None,
                        None,
                    )
                )
                _safe_call(
                    _LIB.FLC_IBUGPredictEx(
                        h,
                        te_leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        None,
                        ctypes.c_int32(n_test),
                        ctypes.c_int32(n_trees),
                        ctypes.c_int32(k),
                        ctypes.c_int32(aff),
                        ctypes.c_int32(1),
                        ctypes.c_double(1.2),
                        ctypes.c_double(0.05),
                        ctypes.c_double(0.1),
                        ctypes.c_int32(0),
                        ctypes.c_int32(2),
                        ctypes.c_int32(0),
                        mm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        vm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        None,
                        None,
                        None,
                        None,
                    )
                )
                np.testing.assert_allclose(mm, mc, rtol=1e-13, atol=1e-13)
                np.testing.assert_allclose(vm, vc, rtol=1e-13, atol=1e-13)
        finally:
            _safe_call(_LIB.FLC_IBUGFree(h))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("policy", ["report", "mean_preserving", "proportional"])
def test_metal_hurdle_reconcile_bit_exact_and_validation(dtype: type, policy: str) -> None:
    """reconcile_hurdle on Metal is 0-ULP bit-exact vs CPU and validates inputs cleanly."""
    rng = np.random.default_rng(303)
    for shape in ((0,), (1,), (2049,), (1025, 7)):
        p_pos = rng.uniform(0.0, 0.9, size=shape).astype(dtype)
        p_neg = rng.uniform(0.0, 0.9, size=shape).astype(dtype)
        mag_pos = rng.uniform(0.0, 100.0, size=shape).astype(dtype)
        mag_neg = rng.uniform(0.0, 100.0, size=shape).astype(dtype)
        if p_pos.size >= 16:
            p_pos.ravel()[:4] = 0.0
            p_neg.ravel()[4:8] = 0.0
            p_pos.ravel()[8:12] = 0.3
            p_neg.ravel()[8:12] = 0.7
            mag_pos.ravel()[12:16] = 0.0
            mag_neg.ravel()[12:16] = 0.0
        rc = reconcile_hurdle(p_pos, p_neg, mag_pos, mag_neg, policy=policy, device="cpu")
        rm = reconcile_hurdle(p_pos, p_neg, mag_pos, mag_neg, policy=policy, device="metal")
        ra = reconcile_hurdle(p_pos, p_neg, mag_pos, mag_neg, policy=policy, device="auto")
        np.testing.assert_array_equal(rm.masses, rc.masses)
        np.testing.assert_array_equal(rm.cond_means, rc.cond_means)
        np.testing.assert_array_equal(rm.signed_mean, rc.signed_mean)
        assert rm.excess_count == rc.excess_count
        assert rm.max_excess == rc.max_excess
        np.testing.assert_array_equal(ra.masses, rc.masses)

    # Subnormals, -0.0, and extreme finite magnitudes (0-ULP exact vs CPU)
    if dtype is np.float64:
        p_ext = np.array([[0.0, -0.0, 1e-310], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]], dtype=np.float64)
        q_ext = np.array([[1e-310, 0.0, -0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]], dtype=np.float64)
        a_ext = np.array([[1e-308, 1e150, 0.0], [1e200, 1e200, 1e200], [1e-320, 1e-320, 1e-320]], dtype=np.float64)
        b_ext = np.array([[0.0, 1e-308, 1e150], [1e100, 1e100, 1e100], [1e-320, 1e-320, 1e-320]], dtype=np.float64)
        rc_ext = reconcile_hurdle(p_ext, q_ext, a_ext, b_ext, policy=policy, device="cpu")
        rm_ext = reconcile_hurdle(p_ext, q_ext, a_ext, b_ext, policy=policy, device="metal")
        np.testing.assert_array_equal(rm_ext.masses, rc_ext.masses)
        np.testing.assert_array_equal(rm_ext.cond_means, rc_ext.cond_means)
        np.testing.assert_array_equal(rm_ext.signed_mean, rc_ext.signed_mean)
        assert rm_ext.excess_count == rc_ext.excess_count
        assert rm_ext.max_excess == rc_ext.max_excess

    # Validation errors must reject invalid probabilities/magnitudes on Metal identically to CPU
    bad_p = np.array([0.2, 1.5, 0.3], dtype=dtype)
    ok = np.array([0.2, 0.2, 0.2], dtype=dtype)
    with pytest.raises(flc.basic.FalcataError, match="probabilities outside"):
        reconcile_hurdle(bad_p, ok, ok, ok, policy=policy, device="metal")
    bad_m = np.array([1.0, -0.5, 1.0], dtype=dtype)
    with pytest.raises(flc.basic.FalcataError, match="magnitudes negative"):
        reconcile_hurdle(ok, ok, bad_m, ok, policy=policy, device="metal")
    bad_nan = np.array([0.2, np.nan, 0.3], dtype=dtype)
    with pytest.raises(flc.basic.FalcataError, match="probabilities not finite"):
        reconcile_hurdle(bad_nan, ok, ok, ok, policy=policy, device="metal")


@pytest.mark.parametrize("split_axis", ["axis_aligned", "sparse_oblique"])
@pytest.mark.parametrize("max_samples", [1025, 2048, 4096])
def test_metal_isolation_forest_large_max_samples_parity(split_axis: str, max_samples: int) -> None:
    """IsolationForest Metal GPU fit supports max_samples > 1024 via global workspace with near-exact CPU parity."""
    rng = np.random.default_rng(707)
    X = rng.standard_normal((5000, 16)).astype(np.float32)
    X[::41, 0] = np.nan
    X[1::53, 3] = np.nan

    if_c = flc.IsolationForest(
        n_estimators=32, max_samples=max_samples, split_axis=split_axis, device_type="cpu", seed=17
    ).fit(X)
    if_m = flc.IsolationForest(
        n_estimators=32, max_samples=max_samples, split_axis=split_axis, device_type="metal", seed=17
    ).fit(X)
    sc_c = if_c.score_samples(X[:400])
    sc_m = if_m.score_samples(X[:400])
    np.testing.assert_allclose(sc_m, sc_c, atol=1e-6, rtol=1e-6)


def test_metal_ibug_empty_batch_invalid_device_and_large_k_heapsort() -> None:
    """Validate device_mode even on empty batches and exercise GPU heapsort path (k > 1024)."""
    rng = np.random.default_rng(808)
    n_train, n_trees = 1200, 12
    train_leaves = rng.integers(0, 8, size=(n_train, n_trees), dtype=np.int32)
    y_train = rng.standard_normal(n_train).astype(np.float64)
    val_leaves = rng.integers(0, 8, size=(16, n_trees), dtype=np.int32)

    h = ctypes.c_void_p()
    _safe_call(
        _LIB.FLC_IBUGCreate(
            train_leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            y_train.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(n_train),
            ctypes.c_int32(n_trees),
            ctypes.byref(h),
        )
    )
    try:
        # Empty batch (num_test=0) must still reject invalid device_mode=99
        ret = _LIB.FLC_IBUGPredictEx(
            h,
            val_leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            None,
            ctypes.c_int32(0),
            ctypes.c_int32(n_trees),
            ctypes.c_int32(5),
            ctypes.c_int32(0),
            ctypes.c_int32(0),
            ctypes.c_double(1.0),
            ctypes.c_double(0.0),
            ctypes.c_double(0.1),
            ctypes.c_int32(0),
            ctypes.c_int32(99),
            ctypes.c_int32(0),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        assert ret != 0

        # Large k > 1024 exercises the GPU in-place heapsort path and exact device-resident moments
        k_big = 1100
        mc = np.empty(16, dtype=np.float64)
        vc = np.empty(16, dtype=np.float64)
        mm = np.empty(16, dtype=np.float64)
        vm = np.empty(16, dtype=np.float64)
        for affinity_mode in (0, 1):
            for weighted in (0, 1):
                _safe_call(
                    _LIB.FLC_IBUGPredictEx(
                        h,
                        val_leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        None,
                        ctypes.c_int32(16),
                        ctypes.c_int32(n_trees),
                        ctypes.c_int32(k_big),
                        ctypes.c_int32(affinity_mode),
                        ctypes.c_int32(weighted),
                        ctypes.c_double(1.0),
                        ctypes.c_double(0.0),
                        ctypes.c_double(0.1),
                        ctypes.c_int32(0),
                        ctypes.c_int32(0),
                        ctypes.c_int32(0),
                        mc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        vc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        None,
                        None,
                        None,
                        None,
                    )
                )
                _safe_call(
                    _LIB.FLC_IBUGPredictEx(
                        h,
                        val_leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        None,
                        ctypes.c_int32(16),
                        ctypes.c_int32(n_trees),
                        ctypes.c_int32(k_big),
                        ctypes.c_int32(affinity_mode),
                        ctypes.c_int32(weighted),
                        ctypes.c_double(1.0),
                        ctypes.c_double(0.0),
                        ctypes.c_double(0.1),
                        ctypes.c_int32(0),
                        ctypes.c_int32(2),
                        ctypes.c_int32(0),
                        mm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        vm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        None,
                        None,
                        None,
                        None,
                    )
                )
                np.testing.assert_allclose(mm, mc, rtol=1e-13, atol=1e-13)
                np.testing.assert_allclose(vm, vc, rtol=1e-13, atol=1e-13)
    finally:
        _safe_call(_LIB.FLC_IBUGFree(h))


def test_metal_isolation_forest_large_unsplit_constant_and_extreme_oblique() -> None:
    """Unsplit large-subsample trees keep exact -0.5 score; extreme +-3e38 sparse-oblique does not overflow."""
    # 1) Unsplit constant tree with max_samples=1500 must score exactly -0.5 on Metal, CPU, and after serialization
    X_const = np.ones((1500, 4), dtype=np.float32)
    m_const = flc.IsolationForest(n_estimators=1, max_samples=1500, device_type="metal", seed=11).fit(X_const)
    sc_m = m_const.score_samples(X_const[:16], device_type="metal")
    sc_c = m_const.score_samples(X_const[:16], device_type="cpu")
    np.testing.assert_array_equal(sc_m, np.full(16, -0.5, dtype=np.float64))
    np.testing.assert_array_equal(sc_c, np.full(16, -0.5, dtype=np.float64))
    np.testing.assert_array_equal(m_const.predict(X_const[:16], device_type="cpu"), np.ones(16, dtype=np.int32))
    m_rt = flc.IsolationForest.from_bytes(m_const.model_to_bytes())
    np.testing.assert_array_equal(m_rt.score_samples(X_const[:16], device_type="cpu"), np.full(16, -0.5))
    np.testing.assert_array_equal(m_rt.score_samples(X_const[:16], device_type="metal"), np.full(16, -0.5))

    # 2) Extreme +-3e38f sparse-oblique with max_samples=1025 must isolate the outlier without float32 overflow
    X_ext = np.full((1025, 2), -3e38, dtype=np.float32)
    X_ext[:, 1] = 0.0
    X_ext[0, 0] = 3e38
    m_obl = flc.IsolationForest(
        n_estimators=8,
        max_samples=1025,
        split_axis="sparse_oblique",
        oblique_num_features=2,
        device_type="metal",
        seed=23,
    ).fit(X_ext)
    sc_ext_m = m_obl.score_samples(X_ext[:10], device_type="metal")
    sc_ext_c = m_obl.score_samples(X_ext[:10], device_type="cpu")
    assert np.all(np.isfinite(sc_ext_m))
    assert np.all(np.isfinite(sc_ext_c))
    assert sc_ext_m[0] < sc_ext_m[1] - 0.1  # outlier isolated cleanly
    np.testing.assert_allclose(sc_ext_m, sc_ext_c, atol=1e-10, rtol=1e-10)
