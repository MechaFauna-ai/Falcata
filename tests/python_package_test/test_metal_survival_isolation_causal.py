# coding: utf-8
"""Tests for Apple Silicon Metal SurvivalForest, IsolationForest, and CausalForest."""

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _has_metal_predictor

pytestmark = pytest.mark.skipif(not _has_metal_predictor(), reason="Apple Silicon Metal GPU not available")


@pytest.mark.parametrize("split_axis", ["axis_aligned", "sparse_oblique"])
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("max_features", [1.0, 0.5])
def test_metal_isolation_forest_fit_score_and_sync_parity(
    split_axis: str, bootstrap: bool, max_features: float
) -> None:
    rng = np.random.default_rng(101)
    X = rng.standard_normal((1200, 16)).astype(np.float32)
    X[rng.random(X.shape) < 0.03] = np.nan
    X[0, 0] = np.inf
    X[1, 1] = -np.inf
    X_te = rng.standard_normal((500, 16)).astype(np.float32)
    X_te[rng.random(X_te.shape) < 0.03] = np.nan
    X_te[0, 0] = np.inf
    X_te[1, 1] = -np.inf

    kw = {
        "n_estimators": 64,
        "max_samples": 128,
        "min_samples_leaf": 2,
        "split_axis": split_axis,
        "max_features": max_features,
        "bootstrap": bootstrap,
        "seed": 42,
    }
    m_cpu = flc.IsolationForest(device_type="cpu", **kw).fit(X)
    m_mtl = flc.IsolationForest(device_type="metal", **kw).fit(X)

    s_cpu = m_cpu.score_samples(X_te, device_type="cpu")
    s_mtl = m_mtl.score_samples(X_te, device_type="metal")
    # Axis-aligned matches CPU bit-for-bit/FP64; oblique uses float32 cos in Box-Muller so check tight tol / correlation.
    if split_axis == "axis_aligned":
        np.testing.assert_allclose(s_mtl, s_cpu, rtol=1e-7, atol=1e-7)
    else:
        assert float(np.corrcoef(s_mtl, s_cpu)[0, 1]) > 0.995
        np.testing.assert_allclose(s_mtl, s_cpu, rtol=5e-2, atol=5e-2)

    # Lazy host sync: scoring Metal-trained model on CPU and round-tripping serialization must match Metal score.
    s_mtl_on_cpu = m_mtl.score_samples(X_te, device_type="cpu")
    np.testing.assert_allclose(s_mtl_on_cpu, s_mtl, rtol=1e-11, atol=1e-11)

    blob = m_mtl.model_to_bytes()
    m_rt = flc.IsolationForest.from_bytes(blob)
    s_rt_m = m_rt.score_samples(X_te, device_type="metal")
    s_rt_c = m_rt.score_samples(X_te, device_type="cpu")
    np.testing.assert_allclose(s_rt_m, s_mtl, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(s_rt_c, s_mtl, rtol=1e-11, atol=1e-11)


def test_metal_isolation_forest_edge_cases_and_auto() -> None:
    rng = np.random.default_rng(202)
    X = rng.standard_normal((1500, 12)).astype(np.float32)
    # Non-page-aligned slice view
    X_slice = np.ascontiguousarray(X[3:])
    m_auto = flc.IsolationForest(n_estimators=32, max_samples=256, device_type="auto", seed=7).fit(X_slice)
    s_auto = m_auto.score_samples(X_slice, device_type="auto")
    s_cpu = m_auto.score_samples(X_slice, device_type="cpu")
    np.testing.assert_allclose(s_auto, s_cpu, rtol=1e-10, atol=1e-10)

    # max_samples > 1024 uses the native Metal global-workspace fit path and scores on Metal
    m_big = flc.IsolationForest(n_estimators=8, max_samples=1200, device_type="metal", seed=9).fit(X)
    s_big_m = m_big.score_samples(X[:200], device_type="metal")
    s_big_c = m_big.score_samples(X[:200], device_type="cpu")
    np.testing.assert_allclose(s_big_m, s_big_c, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("criterion", ["logrank", "breslow", "logrank_score", "cindex", "maxstat"])
def test_metal_survival_forest_all_criteria_and_curves(criterion: str) -> None:
    rng = np.random.default_rng(303)
    n, p = 1200, 12
    X = rng.standard_normal((n, p)).astype(np.float32)
    X[rng.random(X.shape) < 0.03] = np.nan
    lin = 0.8 * np.nan_to_num(X[:, 0]) - 0.6 * np.nan_to_num(X[:, 1]) + 0.4 * np.nan_to_num(X[:, 2])
    t = rng.exponential(np.exp(-lin)).astype(np.float64)
    ev = (rng.random(n) < 0.72).astype(np.uint8)
    w = rng.uniform(0.5, 2.0, n).astype(np.float64)

    X_te = rng.standard_normal((300, p)).astype(np.float32)
    X_te[rng.random(X_te.shape) < 0.03] = np.nan

    kw = {
        "n_estimators": 40,
        "max_depth": 6,
        "max_leaves": 24,
        "criterion": criterion,
        "max_time_grid": 64,
        "random_state": 42,
    }
    sf_c = flc.RandomSurvivalForest(device="cpu", **kw).fit(X, t, ev, sample_weight=w)
    sf_m = flc.RandomSurvivalForest(device="metal", **kw).fit(X, t, ev, sample_weight=w)

    rc = sf_c.predict(X_te, device="cpu")
    rm = sf_m.predict(X_te, device="metal")
    assert float(np.corrcoef(rc, rm)[0, 1]) > 0.99
    # Same model scored on CPU vs Metal must match to float32 precision
    rm_on_cpu = sf_m.predict(X_te, device="cpu")
    np.testing.assert_allclose(rm, rm_on_cpu, rtol=1e-5, atol=1e-5)

    sc_m = sf_m.predict_survival_function(X_te, device="metal")
    sc_c = sf_m.predict_survival_function(X_te, device="cpu")
    np.testing.assert_allclose(sc_m, sc_c, rtol=1e-5, atol=1e-5)

    chf_m = sf_m.predict_cumulative_hazard_function(X_te, device="metal")
    chf_c = sf_m.predict_cumulative_hazard_function(X_te, device="cpu")
    np.testing.assert_allclose(chf_m, chf_c, rtol=1e-5, atol=1e-5)


def test_metal_survival_forest_feature_blocks_and_large_time_grid() -> None:
    rng = np.random.default_rng(404)
    n, p = 1000, 16
    X = rng.standard_normal((n, p)).astype(np.float32)
    t = rng.exponential(np.exp(-(0.7 * X[:, 0] - 0.5 * X[:, 8]))).astype(np.float64)
    ev = (rng.random(n) < 0.75).astype(np.uint8)
    blocks = [0] * 8 + [1] * 8
    bweights = [1.5, 0.7]
    bmtry = [3, 2]

    sf_c = flc.RandomSurvivalForest(
        n_estimators=32,
        criterion="logrank_score",
        max_time_grid=320,  # > 256 to exercise multi-pass curve path
        feature_blocks=blocks,
        block_weights=bweights,
        block_mtry=bmtry,
        honest=True,
        oob_score=True,
        device="cpu",
        random_state=17,
    ).fit(X, t, ev)
    sf_m = flc.RandomSurvivalForest(
        n_estimators=32,
        criterion="logrank_score",
        max_time_grid=320,
        feature_blocks=blocks,
        block_weights=bweights,
        block_mtry=bmtry,
        honest=True,
        oob_score=True,
        device="metal",
        random_state=17,
    ).fit(X, t, ev)

    assert len(sf_m.time_grid_) > 256
    assert abs(sf_m.oob_score_ - sf_c.oob_score_) < 0.03
    X_te = rng.standard_normal((150, p)).astype(np.float32)
    np.testing.assert_allclose(
        sf_m.predict_survival_function(X_te, device="metal"),
        sf_m.predict_survival_function(X_te, device="cpu"),
        rtol=1e-5,
        atol=1e-5,
    )
    # Auto routing works cleanly
    sf_auto = flc.RandomSurvivalForest(n_estimators=20, criterion="logrank_score", device="auto", random_state=17).fit(
        X, t, ev
    )
    assert np.all(np.isfinite(sf_auto.predict(X_te, device="auto")))


@pytest.mark.parametrize("criterion", ["grf", "kl", "euclidean", "chi_squared"])
@pytest.mark.parametrize("honest", [True, False])
def test_metal_causal_forest_all_criteria_and_ate(criterion: str, honest: bool) -> None:
    rng = np.random.default_rng(505)
    n, p = 2000, 10
    X = rng.standard_normal((n, p)).astype(np.float32)
    X[rng.random(X.shape) < 0.02] = np.nan
    w = (rng.random(n) < 0.5).astype(np.float64)
    if criterion == "grf":
        y = (0.5 * np.nan_to_num(X[:, 0]) + w * (1.2 + 0.8 * np.nan_to_num(X[:, 1])) + rng.normal(0, 0.3, n)).astype(
            np.float64
        )
    else:
        prob = 1.0 / (1.0 + np.exp(-(0.5 * np.nan_to_num(X[:, 0]) + w * (1.0 + 0.6 * np.nan_to_num(X[:, 1])))))
        y = (rng.random(n) < prob).astype(np.float64)

    X_te = rng.standard_normal((400, p)).astype(np.float32)
    X_te[rng.random(X_te.shape) < 0.02] = np.nan

    kw = {
        "n_estimators": 40,
        "max_depth": 5,
        "max_leaves": 16,
        "criterion": criterion,
        "honest": honest,
        "orthogonalize": False,
        "normalization_penalty": criterion != "grf",
        "seed": 42,
    }
    cf_c = flc.CausalForest(device_type="cpu", **kw).fit(X, y, w)
    cf_m = flc.CausalForest(device_type="metal", **kw).fit(X, y, w)

    pc, sc = cf_c.predict(X_te, return_std=True)
    pm, sm = cf_m.predict(X_te, return_std=True)
    mask = np.isfinite(pc) & np.isfinite(pm)
    assert np.sum(mask) > 350
    assert float(np.corrcoef(pc[mask], pm[mask])[0, 1]) > 0.99
    assert float(np.nanmedian(np.abs(pc[mask] - pm[mask]))) < 0.05
    if np.any(np.isfinite(sc) & np.isfinite(sm)):
        smask = np.isfinite(sc) & np.isfinite(sm)
        assert float(np.corrcoef(sc[smask], sm[smask])[0, 1]) > 0.95

    ate_c = cf_c.ate(X_te)
    ate_m = cf_m.ate(X_te)
    assert abs(ate_m[0] - ate_c[0]) < 0.05
    assert abs(ate_m[1] - ate_c[1]) < 0.05


def test_metal_isolation_forest_numeric_edge_regressions() -> None:
    # 1. Tiny dataset (< 16 bytes) must not over-read host memory
    X_tiny = np.array([[0.0], [1.0]], dtype=np.float32)
    m_tiny_c = flc.IsolationForest(n_estimators=1, max_samples=2, device_type="cpu", seed=1).fit(X_tiny)
    m_tiny_m = flc.IsolationForest(n_estimators=1, max_samples=2, device_type="metal", seed=1).fit(X_tiny)
    np.testing.assert_allclose(
        m_tiny_m.score_samples(X_tiny, device_type="metal"),
        m_tiny_c.score_samples(X_tiny, device_type="cpu"),
        rtol=1e-7,
        atol=1e-7,
    )

    # 2. Extreme finite range [-3e38, +3e38] must not overflow (hi - lo) to inf
    X_ext = np.array([[-3.0e38, 1.0], [3.0e38, -1.0], [-1.0e38, 0.5], [1.0e38, -0.5]], dtype=np.float32)
    m_ext_c = flc.IsolationForest(n_estimators=16, max_samples=4, device_type="cpu", seed=3).fit(X_ext)
    m_ext_m = flc.IsolationForest(n_estimators=16, max_samples=4, device_type="metal", seed=3).fit(X_ext)
    np.testing.assert_allclose(
        m_ext_m.score_samples(X_ext, device_type="metal"),
        m_ext_c.score_samples(X_ext, device_type="cpu"),
        rtol=1e-6,
        atol=1e-6,
    )

    # 3. Subnormal-residual split threshold near 1e-31f with -inf values
    X_sub = np.array([[-np.inf], [np.float32(1e-31)], [np.float32(1e-31)], [np.float32(2e-31)]], dtype=np.float32)
    m_sub_c = flc.IsolationForest(n_estimators=16, max_samples=4, device_type="cpu", seed=5).fit(X_sub)
    m_sub_m = flc.IsolationForest(n_estimators=16, max_samples=4, device_type="metal", seed=5).fit(X_sub)
    np.testing.assert_allclose(
        m_sub_m.score_samples(X_sub, device_type="metal"),
        m_sub_c.score_samples(X_sub, device_type="cpu"),
        rtol=1e-6,
        atol=1e-6,
    )

    # 4. Sparse oblique with extreme scales (1e-25 and 1e+25) must not underflow/overflow variance
    rng = np.random.default_rng(77)
    base = rng.standard_normal((128, 8)).astype(np.float32)
    for scale in (np.float32(1e-25), np.float32(1e25)):
        Xs = base * scale
        mo_c = flc.IsolationForest(
            n_estimators=16, max_samples=64, split_axis="sparse_oblique", device_type="cpu", seed=11
        ).fit(Xs)
        mo_m = flc.IsolationForest(
            n_estimators=16, max_samples=64, split_axis="sparse_oblique", device_type="metal", seed=11
        ).fit(Xs)
        sc_c = mo_c.score_samples(Xs, device_type="cpu")
        sc_m = mo_m.score_samples(Xs, device_type="metal")
        assert np.all(np.isfinite(sc_m))
        assert float(np.corrcoef(sc_c, sc_m)[0, 1]) > 0.99


def test_metal_causal_forest_precision_and_auto_regressions() -> None:
    # 1. Chi-squared uplift near upper probability clamp (all controls positive, 25 vs 28 treated positive)
    n = 112
    X = np.zeros((n, 2), dtype=np.float32)
    X[:56, 0] = 0.0
    X[56:, 0] = 1.0
    X[:, 1] = np.arange(n, dtype=np.float32) % 2
    w = np.zeros(n, dtype=np.float64)
    w[:28] = 1.0
    w[56:84] = 1.0
    y = np.ones(n, dtype=np.float64)
    y[:3] = 0.0  # 25/28 treated positive on left, 28/28 on right, 28/28 controls positive everywhere
    kw = {
        "n_estimators": 8,
        "max_depth": 3,
        "max_leaves": 8,
        "min_samples_leaf": 10,
        "min_treatment_leaf": 5,
        "subsample_fraction": 1.0,
        "ci_group_size": 1,
        "colsample_fraction": 1.0,
        "criterion": "chi_squared",
        "honest": False,
        "orthogonalize": False,
        "normalization_penalty": False,
        "seed": 19,
    }
    cf_c = flc.CausalForest(device_type="cpu", **kw).fit(X, y, w)
    cf_m = flc.CausalForest(device_type="metal", **kw).fit(X, y, w)
    np.testing.assert_allclose(cf_m.predict(X), cf_c.predict(X), rtol=1e-6, atol=1e-6)

    # 2. Exact alpha_imbalance=0.3 boundary (30 / 70 split out of 100 rows)
    n2 = 100
    X2 = np.zeros((n2, 1), dtype=np.float32)
    X2[30:, 0] = 1.0
    w2 = (np.arange(n2) % 2).astype(np.float64)
    y2 = w2 * np.where(X2[:, 0] > 0.5, 2.0, -2.0)
    kw2 = {
        "n_estimators": 4,
        "max_depth": 2,
        "max_leaves": 4,
        "min_samples_leaf": 10,
        "min_treatment_leaf": 5,
        "alpha_imbalance": 0.3,
        "subsample_fraction": 1.0,
        "ci_group_size": 1,
        "colsample_fraction": 1.0,
        "criterion": "grf",
        "honest": False,
        "orthogonalize": False,
        "seed": 23,
    }
    cf2_c = flc.CausalForest(device_type="cpu", **kw2).fit(X2, y2, w2)
    cf2_m = flc.CausalForest(device_type="metal", **kw2).fit(X2, y2, w2)
    np.testing.assert_allclose(cf2_m.predict(X2), cf2_c.predict(X2), rtol=1e-6, atol=1e-6)

    # 3. Continuous treatment with constant-W left child & alpha_imbalance=0 (var_w_tol noise test)
    rng = np.random.default_rng(29)
    n3 = 200
    X3 = np.zeros((n3, 2), dtype=np.float32)
    X3[:80, 0] = 0.0
    X3[80:, 0] = 1.0
    X3[:, 1] = rng.standard_normal(n3).astype(np.float32)
    w3 = np.empty(n3, dtype=np.float64)
    w3[:80] = 0.3  # exact constant non-dyadic W on left child => zero variance
    w3[80:] = rng.normal(0.0, 1.0, n3 - 80)
    y3 = 1.5 * w3 * (X3[:, 1] > 0.0) + rng.normal(0.0, 0.1, n3)
    kw3 = {
        "n_estimators": 8,
        "max_depth": 3,
        "max_leaves": 8,
        "min_samples_leaf": 10,
        "alpha_imbalance": 0.0,
        "subsample_fraction": 1.0,
        "ci_group_size": 1,
        "colsample_fraction": 1.0,
        "criterion": "grf",
        "honest": False,
        "orthogonalize": False,
        "seed": 31,
    }
    cf3_c = flc.CausalForest(device_type="cpu", **kw3).fit(X3, y3, w3)
    cf3_m = flc.CausalForest(device_type="metal", **kw3).fit(X3, y3, w3)
    np.testing.assert_allclose(cf3_m.predict(X3), cf3_c.predict(X3), rtol=1e-5, atol=1e-5)

    # 4. device_type="auto" through Python/C API works cleanly
    cf_auto = flc.CausalForest(device_type="auto", **kw2).fit(X2, y2, w2)
    np.testing.assert_allclose(cf_auto.predict(X2), cf2_c.predict(X2), rtol=1e-6, atol=1e-6)


def test_metal_survival_cindex_missing_tie_breaking() -> None:
    # 31 uncensored observations with symmetric times and the median row missing on feature 0:
    # missing-left and missing-right yield identical C-index split scores; Metal must match CPU (default_left=1).
    n = 31
    t = np.arange(1, n + 1, dtype=np.float64)
    ev = np.ones(n, dtype=np.uint8)
    X = np.zeros((n, 1), dtype=np.float32)
    X[:15, 0] = 0.0
    X[15, 0] = np.nan
    X[16:, 0] = 1.0
    kw = {
        "n_estimators": 4,
        "max_depth": 2,
        "max_leaves": 4,
        "min_samples_leaf": 5,
        "min_events_leaf": 5,
        "bootstrap": False,
        "subsample_fraction": 1.0,
        "criterion": "cindex",
        "random_state": 37,
    }
    sf_c = flc.RandomSurvivalForest(device="cpu", **kw).fit(X, t, ev)
    sf_m = flc.RandomSurvivalForest(device="metal", **kw).fit(X, t, ev)
    X_nan = np.array([[np.nan], [0.0], [1.0]], dtype=np.float32)
    np.testing.assert_allclose(
        sf_m.predict(X_nan, device="metal"),
        sf_c.predict(X_nan, device="cpu"),
        rtol=1e-5,
        atol=1e-5,
    )


def test_metal_claude_codex_additional_regressions() -> None:
    # 1. IsolationForest: unsplit 46-row constant tree must give exact inlier score -0.5 (predict == +1)
    X_const = np.zeros((46, 2), dtype=np.float32)
    m_c = flc.IsolationForest(n_estimators=1, max_samples=46, device_type="cpu", seed=1).fit(X_const)
    m_m = flc.IsolationForest(n_estimators=1, max_samples=46, device_type="metal", seed=1).fit(X_const)
    np.testing.assert_allclose(
        m_m.score_samples(X_const, device_type="metal"),
        m_c.score_samples(X_const, device_type="cpu"),
        rtol=1e-12,
        atol=1e-12,
    )
    assert np.all(m_m.predict(X_const) == 1)

    # 2. IsolationForest: oblique constant 2e38 column must not corrupt serialized bytes
    X_huge = np.column_stack(
        [
            np.full(32, np.float32(2.0e38), dtype=np.float32),
            np.arange(32, dtype=np.float32),
        ]
    )
    mo_m = flc.IsolationForest(
        n_estimators=8, max_samples=32, split_axis="sparse_oblique", device_type="metal", seed=7
    ).fit(X_huge)
    blob = mo_m.model_to_bytes()
    mo_rt = flc.IsolationForest.from_bytes(blob)
    np.testing.assert_allclose(
        mo_rt.score_samples(X_huge, device_type="metal"),
        mo_m.score_samples(X_huge, device_type="metal"),
        rtol=1e-10,
        atol=1e-10,
    )

    # 3. IsolationForest: -inf + 1e-25f host sync & serialization parity, and -inf + -FLT_MAX split parity
    for val in (np.float32(1e-25), -np.finfo(np.float32).max):
        X_inf = np.array([[-np.inf], [val], [val]], dtype=np.float32)
        mi_c = flc.IsolationForest(n_estimators=8, max_samples=3, device_type="cpu", seed=3).fit(X_inf)
        mi_m = flc.IsolationForest(n_estimators=8, max_samples=3, device_type="metal", seed=3).fit(X_inf)
        s_m = mi_m.score_samples(X_inf, device_type="metal")
        s_c = mi_c.score_samples(X_inf, device_type="cpu")
        s_sync = mi_m.score_samples(X_inf, device_type="cpu")
        mi_rt = flc.IsolationForest.from_bytes(mi_m.model_to_bytes())
        np.testing.assert_allclose(s_m, s_c, rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(s_sync, s_m, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(mi_rt.score_samples(X_inf, device_type="cpu"), s_m, rtol=1e-10, atol=1e-10)

    # 4. CausalForest: right-child constant-W & weighted constant-W must be rejected like CPU
    X_rc = np.array([[0.0], [0.0], [1.0], [1.0]], dtype=np.float32)
    w_rc = np.array([0.0, 0.1, 1.5, 1.5], dtype=np.float64)
    y_rc = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    kw_rc = {
        "n_estimators": 2,
        "max_depth": 2,
        "max_leaves": 4,
        "min_samples_leaf": 1,
        "alpha_imbalance": 0.0,
        "subsample_fraction": 1.0,
        "ci_group_size": 1,
        "colsample_fraction": 1.0,
        "honest": False,
        "orthogonalize": False,
        "stabilize_splits": False,
        "seed": 11,
    }
    for sw in (None, np.array([1.3, 0.7, 1.1, 0.9], dtype=np.float64)):
        cf_c = flc.CausalForest(device_type="cpu", **kw_rc).fit(X_rc, y_rc, w_rc, sample_weight=sw)
        cf_m = flc.CausalForest(device_type="metal", **kw_rc).fit(X_rc, y_rc, w_rc, sample_weight=sw)
        np.testing.assert_allclose(cf_m.predict(X_rc), cf_c.predict(X_rc), rtol=1e-6, atol=1e-6)

    # 5. CausalForest: huge-scale GRF outcomes (±1e18 * W) must not overflow intermediate scaled_r^2
    n_h = 64
    X_h = np.zeros((n_h, 1), dtype=np.float32)
    X_h[32:, 0] = 1.0
    w_h = (np.arange(n_h) % 2).astype(np.float64)
    y_h = np.where(X_h[:, 0] > 0.5, 1e18, -1e18) * w_h
    kw_h = {
        "n_estimators": 4,
        "max_depth": 2,
        "max_leaves": 4,
        "min_samples_leaf": 8,
        "min_treatment_leaf": 4,
        "subsample_fraction": 1.0,
        "ci_group_size": 1,
        "colsample_fraction": 1.0,
        "honest": False,
        "orthogonalize": False,
        "seed": 13,
    }
    cfh_c = flc.CausalForest(device_type="cpu", **kw_h).fit(X_h, y_h, w_h)
    cfh_m = flc.CausalForest(device_type="metal", **kw_h).fit(X_h, y_h, w_h)
    np.testing.assert_allclose(cfh_m.predict(X_h), cfh_c.predict(X_h), rtol=1e-5, atol=1e-5)

    # 6. SurvivalForest: exact C-index split with tiny positive score (~4.77e-7 > 1e-10) must split like CPU
    n_s = 2048
    t_s = np.arange(1, n_s + 1, dtype=np.float64)
    ev_s = np.ones(n_s, dtype=np.uint8)
    X_s = np.zeros((n_s, 1), dtype=np.float32)
    X_s[512:1536, 0] = 1.0
    X_s[511, 0] = 1.0
    X_s[512, 0] = 0.0
    kw_s = {
        "n_estimators": 2,
        "max_depth": 2,
        "max_leaves": 4,
        "min_samples_leaf": 10,
        "min_events_leaf": 10,
        "bootstrap": False,
        "subsample_fraction": 1.0,
        "criterion": "cindex",
        "random_state": 41,
    }
    sfs_c = flc.RandomSurvivalForest(device="cpu", **kw_s).fit(X_s, t_s, ev_s)
    sfs_m = flc.RandomSurvivalForest(device="metal", **kw_s).fit(X_s, t_s, ev_s)
    X_probe = np.array([[0.0], [1.0]], dtype=np.float32)
    np.testing.assert_allclose(
        sfs_m.predict(X_probe, device="metal"),
        sfs_c.predict(X_probe, device="cpu"),
        rtol=1e-5,
        atol=1e-5,
    )
