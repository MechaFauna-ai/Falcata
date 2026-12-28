# coding: utf-8
"""Metal parity, feature-limit (#1239), and auto-routing (#1222) tests for
ObliquePool, CatSetForest, and EBM."""

import ctypes

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _has_metal_predictor
from falcata.oblique import _C_API_DTYPE_FLOAT32, _C_API_DTYPE_FLOAT64, _FLC_OBLIQUE_SHOULD_USE_METAL

pytestmark = pytest.mark.skipif(
    not _has_metal_predictor(),
    reason="Apple Silicon Metal backend is not available",
)


# ---------------------------------------------------------------------------
# 1. ObliquePool Metal tests (tile32, simd, tiled, direct, RankGauss, auto)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("nrow", "ncol", "num_proj", "density", "rank_gauss"),
    [
        (257, 16, 16, 3.0, False),  # tile32 non-multiple of 32
        (513, 64, 64, 3.0, True),  # tile32 boundary + RankGauss
        (300, 96, 48, 3.0, False),  # simd (64 < ncol <= 128)
        (300, 96, 48, 3.0, True),  # simd + RankGauss
        (128, 200, 96, 6.0, False),  # tiled (128 < ncol <= 1024, total_terms >= ncol)
        (128, 200, 96, 6.0, True),  # tiled + RankGauss
        (128, 16, 4, 3.0, False),  # direct (num_proj < 8)
        (128, 16, 4, 3.0, True),  # direct + RankGauss
    ],
)
def test_oblique_metal_kernels_parity(nrow, ncol, num_proj, density, rank_gauss):
    rng = np.random.default_rng(100 + ncol + num_proj + int(rank_gauss))
    X = rng.standard_normal((nrow, ncol)).astype(np.float32)
    X[rng.random(X.shape) < 0.05] = np.nan
    pool = flc.ObliquePool(num_projections=num_proj, density=density, rank_gauss=rank_gauss, seed=42).fit(X)
    if 128 < ncol <= 1024 and num_proj >= 16:
        assert pool.weights_ is not None
        assert sum(len(w) for w in pool.weights_) >= ncol
    ref = pool.transform(X, device="cpu")
    got = pool.transform(X, device="metal")
    got_auto = pool.transform(X, device="auto")
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(got_auto, ref, rtol=1e-4, atol=1e-5, equal_nan=True)


def test_oblique_metal_auto_crossover_c_api():
    """Verify FLC_ObliqueShouldUseMetal routes below crossover to CPU and above to Metal."""
    assert _FLC_OBLIQUE_SHOULD_USE_METAL is not None
    flag = ctypes.c_int(-1)
    # Small RankGauss -> CPU
    assert (
        _FLC_OBLIQUE_SHOULD_USE_METAL(
            50_000, 32, 96, 1, _C_API_DTYPE_FLOAT32, _C_API_DTYPE_FLOAT32, 1, ctypes.byref(flag)
        )
        == 0
    )
    assert flag.value == 0
    # Large RankGauss (1M x 32 = 32M >= 24M) -> Metal
    assert (
        _FLC_OBLIQUE_SHOULD_USE_METAL(
            1_000_000, 32, 192, 1, _C_API_DTYPE_FLOAT32, _C_API_DTYPE_FLOAT32, 1, ctypes.byref(flag)
        )
        == 0
    )
    assert flag.value == 1
    # Float64 output -> CPU even for large RankGauss
    assert (
        _FLC_OBLIQUE_SHOULD_USE_METAL(
            1_000_000, 32, 192, 1, _C_API_DTYPE_FLOAT32, _C_API_DTYPE_FLOAT64, 1, ctypes.byref(flag)
        )
        == 0
    )
    assert flag.value == 0
    # Typical raw -> CPU; giant raw arithmetic -> Metal
    assert (
        _FLC_OBLIQUE_SHOULD_USE_METAL(
            250_000, 64, 768, 0, _C_API_DTYPE_FLOAT32, _C_API_DTYPE_FLOAT32, 1, ctypes.byref(flag)
        )
        == 0
    )
    assert flag.value == 0
    assert (
        _FLC_OBLIQUE_SHOULD_USE_METAL(
            1_000_000, 64, 8192, 0, _C_API_DTYPE_FLOAT32, _C_API_DTYPE_FLOAT32, 1, ctypes.byref(flag)
        )
        == 0
    )
    assert flag.value == 1


def test_oblique_metal_dtypes_and_strided_views():
    rng = np.random.default_rng(7)
    X_big = rng.standard_normal((500, 40)).astype(np.float32)
    X_view = X_big[3:403:2, ::1]  # non-page-aligned strided view
    pool = flc.ObliquePool(num_projections=32, rank_gauss=True, seed=7).fit(X_big)
    ref = pool.transform(X_view, device="cpu")
    got = pool.transform(X_view, device="metal")
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)

    # float64 input and float64 output
    X64 = rng.standard_normal((200, 32)).astype(np.float64)
    pool64 = flc.ObliquePool(num_projections=24, rank_gauss=True, seed=11).fit(X64)
    ref64 = pool64.transform(X64, dtype=np.float64, device="cpu")
    got64 = pool64.transform(X64, dtype=np.float64, device="metal")
    assert got64.dtype == np.float64
    np.testing.assert_allclose(got64, ref64, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. CatSetForest Metal tests (hist subtraction, TG privatization, >32 classes)
# ---------------------------------------------------------------------------


def _make_catset_data(rng, n, num_num, vocabs, tokens_per_row=3):
    X_num = rng.standard_normal((n, num_num)).astype(np.float32) if num_num > 0 else None
    if X_num is not None:
        X_num[rng.random(X_num.shape) < 0.04] = np.nan
    sets = []
    offs = np.arange(0, tokens_per_row * n + 1, tokens_per_row, dtype=np.int64)
    for v in vocabs:
        toks = rng.integers(0, v, size=(n, tokens_per_row), dtype=np.int32)
        sets.append((offs, toks.ravel(), v))
    return X_num, sets


@pytest.mark.parametrize(("objective", "num_class"), [("regression", None), ("binary", None), ("multiclass", 5)])
@pytest.mark.parametrize("boosting_type", ["gbdt", "rf"])
def test_catset_metal_fit_predict_parity(objective, num_class, boosting_type):
    rng = np.random.default_rng(123)
    n = 1500
    X_num, sets = _make_catset_data(rng, n, num_num=8, vocabs=[48, 320])  # tests both V<=256 and V>256
    signal = 0.6 * np.nan_to_num(X_num[:, 0]) - 0.5 * np.nan_to_num(X_num[:, 1])
    if objective == "regression":
        y = signal + rng.normal(0, 0.2, n)
    elif objective == "binary":
        y = (signal > 0).astype(np.int32)
    else:
        y = rng.integers(0, num_class, size=n, dtype=np.int32)

    kw = {
        "objective": objective,
        "num_class": num_class,
        "boosting_type": boosting_type,
        "n_estimators": 8,
        "max_depth": 5,
        "max_leaves": 15,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "random_state": 42,
    }
    m_cpu = flc.CatSetForest(device="cpu", **kw).fit(sets, y, X_num=X_num)
    m_mtl = flc.CatSetForest(device="metal", **kw).fit(sets, y, X_num=X_num)
    m_auto = flc.CatSetForest(device="auto", **kw).fit(sets, y, X_num=X_num)

    p_cpu = m_cpu.predict(sets, X_num=X_num, device="cpu")
    p_mtl = m_mtl.predict(sets, X_num=X_num, device="metal")
    p_auto = m_auto.predict(sets, X_num=X_num, device="auto")
    np.testing.assert_allclose(p_mtl, p_cpu, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(p_auto, p_cpu, rtol=1e-10, atol=1e-10)


def test_catset_metal_over_32_classes_native():
    """Issue #1239: CatSetForest Metal prediction supports >32 classes natively on GPU."""
    rng = np.random.default_rng(999)
    n = 1200
    n_classes = 40
    X_num, sets = _make_catset_data(rng, n, num_num=6, vocabs=[32])
    y = rng.integers(0, n_classes, size=n, dtype=np.int32)
    kw = {
        "objective": "multiclass",
        "num_class": n_classes,
        "n_estimators": 4,
        "max_depth": 4,
        "max_leaves": 7,
        "random_state": 42,
    }
    m_cpu = flc.CatSetForest(device="cpu", **kw).fit(sets, y, X_num=X_num)
    m_mtl = flc.CatSetForest(device="metal", **kw).fit(sets, y, X_num=X_num)
    assert m_mtl.predict(sets, X_num=X_num, device="metal").shape == (n, n_classes)
    np.testing.assert_allclose(
        m_mtl.predict(sets, X_num=X_num, device="metal"),
        m_cpu.predict(sets, X_num=X_num, device="cpu"),
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        m_cpu.predict(sets, X_num=X_num, raw_score=True, device="metal"),
        m_cpu.predict(sets, X_num=X_num, raw_score=True, device="cpu"),
        rtol=1e-10,
        atol=1e-10,
    )


def test_catset_metal_large_partition_and_auto_above_crossover():
    """Exercise parallel OpenMP partitioning (cnt >= 16384), set-only features, and auto > crossover."""
    rng = np.random.default_rng(77)
    n = 20_000
    _, sets = _make_catset_data(rng, n, num_num=0, vocabs=[64, 100])
    y = (sets[0][1].reshape(n, 3)[:, 0] < 20).astype(np.float64) + rng.normal(0, 0.3, n)
    kw = {"n_estimators": 4, "max_depth": 4, "max_leaves": 9, "random_state": 42, "n_jobs": 4}
    m_cpu = flc.CatSetForest(device="cpu", **kw).fit(sets, y)
    m_mtl = flc.CatSetForest(device="metal", **kw).fit(sets, y)
    np.testing.assert_allclose(
        m_mtl.predict(sets, device="metal"),
        m_cpu.predict(sets, device="cpu"),
        rtol=1e-10,
        atol=1e-10,
    )

    # Above CatSet auto crossover (nrow * (num_num + 2*num_set) >= 800k -> Metal)
    n_big = 55_000
    X_big, sets_big = _make_catset_data(rng, n_big, num_num=12, vocabs=[32, 32])
    y_big = 0.5 * np.nan_to_num(X_big[:, 0]) + rng.normal(0, 0.2, n_big)
    kw_big = {"n_estimators": 2, "max_depth": 4, "max_leaves": 7, "random_state": 42}
    mb_cpu = flc.CatSetForest(device="cpu", **kw_big).fit(sets_big, y_big, X_num=X_big)
    mb_auto = flc.CatSetForest(device="auto", **kw_big).fit(sets_big, y_big, X_num=X_big)
    np.testing.assert_allclose(
        mb_auto.predict(sets_big, X_num=X_big, device="auto"),
        mb_cpu.predict(sets_big, X_num=X_big, device="cpu"),
        rtol=1e-10,
        atol=1e-10,
    )


# ---------------------------------------------------------------------------
# 3. EBM Metal tests (fused & multi-tile, >16 classes, >64 leaves, auto)
# ---------------------------------------------------------------------------


def test_ebm_metal_regression_and_binary_parity():
    rng = np.random.default_rng(42)
    n = 4000
    X = rng.standard_normal((n, 8)).astype(np.float32)
    X[:, 6] = rng.integers(0, 12, size=n).astype(np.float32)  # categorical
    X[rng.random(X.shape) < 0.03] = np.nan
    y = (
        0.8 * np.nan_to_num(X[:, 0])
        - 0.5 * np.nan_to_num(X[:, 1])
        + 0.4 * np.nan_to_num(X[:, 0] * X[:, 1])
        + rng.normal(0, 0.25, n)
    )

    kw = {
        "max_rounds": 40,
        "outer_bags": 4,
        "interactions": 3,
        "max_interaction_rounds": 20,
        "categorical_features": [6],
        "monotone_constraints": [0, 0, 1, -1, 0, 0, 0, 0],
        "random_state": 42,
    }
    ec = flc.EBMRegressor(device="cpu", **kw).fit(X, y)
    em = flc.EBMRegressor(device="metal", **kw).fit(X, y)
    ea = flc.EBMRegressor(device="auto", **kw).fit(X, y)
    pc = ec.predict(X, device="cpu")
    pm = em.predict(X, device="metal")
    pa = ea.predict(X, device="auto")
    np.testing.assert_allclose(pm, pc, rtol=1e-3, atol=2e-3)
    np.testing.assert_allclose(pa, pc, rtol=1e-3, atol=2e-3)

    lc = ec.explain_local(X, device="cpu")["contributions"]
    lm = ec.explain_local(X, device="metal")["contributions"]
    np.testing.assert_allclose(lm, lc, rtol=1e-5, atol=1e-5)

    # Binary classification
    yb = (y > np.median(y)).astype(np.int32)
    bc = flc.EBMClassifier(device="cpu", **kw).fit(X, yb)
    bm = flc.EBMClassifier(device="metal", **kw).fit(X, yb)
    np.testing.assert_allclose(
        bm.predict_proba(X, device="metal"),
        bc.predict_proba(X, device="cpu"),
        rtol=2e-3,
        atol=2e-3,
    )


def test_ebm_metal_over_16_classes_native():
    """Issue #1239: EBM Metal supports >16 classes in main, FAST, interactions, predict, explain."""
    rng = np.random.default_rng(314)
    n = 1600
    n_classes = 22
    X = rng.standard_normal((n, 6)).astype(np.float32)
    y = rng.integers(0, n_classes, size=n, dtype=np.int32)
    kw = {
        "max_rounds": 12,
        "outer_bags": 2,
        "interactions": 2,
        "max_interaction_rounds": 6,
        "random_state": 42,
    }
    mc_cpu = flc.EBMClassifier(device="cpu", **kw).fit(X, y)
    mc_mtl = flc.EBMClassifier(device="metal", **kw).fit(X, y)

    p_cpu = mc_cpu.predict_proba(X, device="cpu")
    p_mtl = mc_mtl.predict_proba(X, device="metal")
    assert p_mtl.shape == (n, n_classes)
    np.testing.assert_allclose(p_mtl, p_cpu, rtol=1e-3, atol=2e-3)

    # Direct predict/explain parity on the exact same model for >16 classes
    np.testing.assert_allclose(
        mc_cpu.predict_proba(X, device="metal"),
        mc_cpu.predict_proba(X, device="cpu"),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        mc_cpu.explain_local(X, device="metal")["contributions"],
        mc_cpu.explain_local(X, device="cpu")["contributions"],
        rtol=1e-5,
        atol=1e-5,
    )


def test_ebm_metal_over_64_leaves_and_weighted_cancellation():
    """Issue #1239: EBM Metal supports >64 main & interaction leaves and resists weighted cancellation."""
    rng = np.random.default_rng(2718)
    n = 3500
    X = rng.standard_normal((n, 4)).astype(np.float32)
    y = np.sin(3.0 * X[:, 0]) + np.cos(3.0 * X[:, 1]) + 0.5 * X[:, 0] * X[:, 1] + 0.1 * rng.standard_normal(n)
    kw = {
        "max_rounds": 6,
        "outer_bags": 2,
        "max_leaves": 100,
        "interactions": [(0, 1)],
        "max_interaction_rounds": 4,
        "max_interaction_leaves": 160,
        "early_stopping_rounds": 0,
        "random_state": 42,
    }
    ec = flc.EBMRegressor(device="cpu", **kw).fit(X, y)
    em = flc.EBMRegressor(device="metal", **kw).fit(X, y)
    np.testing.assert_allclose(em.predict(X, device="metal"), ec.predict(X, device="cpu"), rtol=5e-3, atol=5e-3)

    # Extreme weight ratio cancellation regression test (2e8 + 2 rounds to 2e8 in float32)
    X_w = np.array([[0.0], [0.0], [1.0], [1.0]], dtype=np.float32)
    y_w = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    w_w = np.array([1e8, 1e8, 1.0, 1.0], dtype=np.float64)
    kw_w = {
        "max_rounds": 5,
        "outer_bags": 1,
        "validation_size": 0.0,
        "max_leaves": 65,
        "min_samples_leaf": 2,
        "l2_reg": 0.0,
        "interactions": 0,
        "early_stopping_rounds": 0,
        "random_state": 42,
    }
    wc = flc.EBMRegressor(device="cpu", **kw_w).fit(X_w, y_w, sample_weight=w_w)
    wm = flc.EBMRegressor(device="metal", **kw_w).fit(X_w, y_w, sample_weight=w_w)
    pc_w = wc.predict(X_w, device="cpu")
    pm_w = wm.predict(X_w, device="metal")
    assert pm_w[2] > pm_w[0] + 1e-3  # split must not be dropped by cancellation
    np.testing.assert_allclose(pm_w, pc_w, rtol=1e-4, atol=1e-4)


def test_ebm_metal_multitile_auto_and_xor_fallback():
    """Exercise multi-tile path (nrow > 24576), auto above crossover, and exact 4-quadrant XOR fallback."""
    rng = np.random.default_rng(55)
    # Multi-tile path (>24576 rows) and above EBM auto crossover (35k * 8 = 280k >= 240k -> Metal)
    n = 35_000
    X = rng.standard_normal((n, 6)).astype(np.float32)
    y = 0.7 * X[:, 0] - 0.5 * X[:, 1] + 0.3 * X[:, 0] * X[:, 1] + rng.normal(0, 0.2, n)
    kw = {"max_rounds": 6, "outer_bags": 8, "interactions": [(0, 1)], "max_interaction_rounds": 3, "random_state": 42}
    ec = flc.EBMRegressor(device="cpu", **kw).fit(X, y)
    em = flc.EBMRegressor(device="metal", **kw).fit(X, y)
    ea = flc.EBMRegressor(device="auto", **kw).fit(X, y)
    np.testing.assert_allclose(em.predict(X, device="metal"), ec.predict(X, device="cpu"), rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(ea.predict(X, device="auto"), ec.predict(X, device="cpu"), rtol=5e-3, atol=5e-3)

    # Pure symmetric XOR with validation_size=0.0 so greedy binary 2D splits stall and 4-quadrant fallback activates
    n_xor = 4000
    X_xor = np.column_stack(
        [
            np.where(np.arange(n_xor) % 2 == 0, -1.0, 1.0),
            np.where((np.arange(n_xor) // 2) % 2 == 0, -1.0, 1.0),
        ]
    ).astype(np.float32)
    y_xor = (X_xor[:, 0] * X_xor[:, 1]).astype(np.float64)
    kw_xor = {
        "max_rounds": 5,
        "outer_bags": 1,
        "validation_size": 0.0,
        "interactions": [(0, 1)],
        "max_interaction_rounds": 10,
        "max_interaction_leaves": 4,
        "early_stopping_rounds": 0,
        "random_state": 42,
    }
    xc = flc.EBMRegressor(device="cpu", **kw_xor).fit(X_xor, y_xor)
    xm = flc.EBMRegressor(device="metal", **kw_xor).fit(X_xor, y_xor)
    pm_xor = xm.predict(X_xor, device="metal")
    pc_xor = xc.predict(X_xor, device="cpu")
    assert np.max(np.abs(pm_xor)) > 0.05  # nonzero 4-quadrant XOR interaction must be learned
    np.testing.assert_allclose(pm_xor, pc_xor, rtol=1e-4, atol=1e-4)


def test_ebm_metal_batch_precision_and_weighted_quadrant_recovery(capfd):
    """Verify float2 predict precision across auto batch crossover and 2D quadrant cancellation recovery."""
    # Batch-size invariance with large-magnitude targets where float32 term rounding would lose ~50 units
    X_big = np.array([[0.0], [0.0], [1.0], [1.0]], dtype=np.float32)
    y_big = np.array([0.0, 0.0, 10_000_000_100.0, 10_000_000_100.0], dtype=np.float64)
    ebm_big = flc.EBMRegressor(
        device="cpu",
        max_rounds=1,
        learning_rate=1.0,
        outer_bags=1,
        validation_size=0.0,
        l2_reg=0.0,
        interactions=0,
        early_stopping_rounds=0,
        min_samples_leaf=2,
        n_jobs=1,
        random_state=42,
    ).fit(X_big, y_big)
    p_cpu_1 = ebm_big.predict(X_big[:1], device="cpu")
    p_metal_1 = ebm_big.predict(X_big[:1], device="metal")
    X_batch = np.repeat(X_big[:1], 300_005, axis=0)
    p_auto_small = ebm_big.predict(X_big[:1], device="auto")
    p_auto_large = ebm_big.predict(X_batch, device="auto")
    np.testing.assert_allclose(p_metal_1, p_cpu_1, rtol=1e-12, atol=1e-4)
    np.testing.assert_allclose(p_auto_large[0], p_auto_small[0], rtol=1e-12, atol=1e-4)

    # Extreme weight ratio 2x2 XOR (tests 4-quadrant cancellation recovery in both fused & multi-tile paths)
    X_q = np.array(
        [[0, 0], [0, 0], [0, 1], [0, 1], [1, 0], [1, 0], [1, 1], [1, 1]],
        dtype=np.float32,
    )
    y_q = np.array([2.0**-27, 2.0**-27, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    w_q = np.array([2.0**27, 2.0**27, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    for max_inter_leaves in (4, 80):
        kw_q = {
            "max_rounds": 1,
            "outer_bags": 1,
            "validation_size": 0.0,
            "min_samples_leaf": 2,
            "l2_reg": 0.0,
            "interactions": [(0, 1)],
            "max_interaction_rounds": 5,
            "max_interaction_leaves": max_inter_leaves,
            "early_stopping_rounds": 0,
            "random_state": 42,
        }
        qc = flc.EBMRegressor(device="cpu", **kw_q).fit(X_q, y_q, sample_weight=w_q)
        qm = flc.EBMRegressor(device="metal", **kw_q).fit(X_q, y_q, sample_weight=w_q)
        pc_q = qc.predict(X_q, device="cpu")
        pm_q = qm.predict(X_q, device="metal")
        assert abs(pm_q[-1] - pm_q[2]) > 0.05  # joint 4-quadrant split must not be dropped
        np.testing.assert_allclose(pm_q, pc_q, rtol=1e-3, atol=1e-3)

    captured = capfd.readouterr()
    combined = captured.out + captured.err
    assert "falling back to CPU" not in combined
