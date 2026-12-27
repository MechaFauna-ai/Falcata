# coding: utf-8
"""Comprehensive tests for Apple Silicon Metal acceleration across all 6 specialized estimators."""

import pickle

import numpy as np
import pytest

import falcata
from falcata.basic import _has_metal_predictor

pytestmark = pytest.mark.skipif(
    not _has_metal_predictor(),
    reason="Apple Silicon Metal backend is not available on this host",
)


# ---------------------------------------------------------------------------
# 1. IsolationForest
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split_axis", ["axis_aligned", "sparse_oblique"])
@pytest.mark.parametrize("device_type", ["metal", "auto"])
def test_isolation_forest_metal_parity_and_roundtrip(split_axis, device_type, tmp_path):
    rng = np.random.default_rng(123)
    X_in = rng.normal(0.0, 1.0, size=(600, 12)).astype(np.float32)
    X_out = rng.normal(6.0, 0.5, size=(40, 12)).astype(np.float32)
    X = np.vstack([X_in, X_out])
    X[5, 2] = np.nan
    X[10, 4] = np.inf
    X[11, 4] = -np.inf

    if_cpu = falcata.IsolationForest(
        n_estimators=100,
        max_samples=128,
        split_axis=split_axis,
        contamination=0.06,
        device_type="cpu",
        seed=77,
    ).fit(X)
    if_mtl = falcata.IsolationForest(
        n_estimators=100,
        max_samples=128,
        split_axis=split_axis,
        contamination=0.06,
        device_type=device_type,
        seed=77,
    ).fit(X)

    s_cpu = if_cpu.score_anomaly(X)
    s_mtl = if_mtl.score_anomaly(X)
    np.testing.assert_allclose(s_mtl, s_cpu, rtol=1e-5, atol=1e-5)
    assert abs(if_mtl.offset_ - if_cpu.offset_) < 1e-5

    # Outliers should clearly score higher than inliers
    assert float(np.mean(s_mtl[600:])) > float(np.mean(s_mtl[:600])) + 0.1

    # Cross-device scoring parity
    np.testing.assert_allclose(if_cpu.score_anomaly(X, device_type="metal"), s_cpu, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(if_mtl.score_anomaly(X, device_type="cpu"), s_cpu, rtol=1e-5, atol=1e-5)

    # Empty input edge case
    empty_scores = if_mtl.score_anomaly(np.empty((0, 12), dtype=np.float32))
    assert empty_scores.shape == (0,)

    # File + bytes + pickle serialization roundtrip
    model_path = tmp_path / f"if_{split_axis}.flif"
    if_mtl.save_model(model_path)
    loaded = falcata.IsolationForest.load_model(model_path, device_type="metal")
    np.testing.assert_allclose(loaded.score_anomaly(X), s_mtl, rtol=1e-6, atol=1e-6)

    unpickled = pickle.loads(pickle.dumps(if_mtl))
    np.testing.assert_allclose(unpickled.score_anomaly(X), s_mtl, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. EBM (EBMRegressor & EBMClassifier)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["metal", "auto"])
def test_ebm_regressor_metal_parity_and_roundtrip(device, tmp_path):
    rng = np.random.default_rng(42)
    n, p = 800, 6
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[:, 4] = rng.integers(0, 5, size=n).astype(np.float32)  # categorical
    X[rng.random((n, p)) < 0.03] = np.nan
    y = (
        2.0 * np.nan_to_num(X[:, 0])
        - 1.5 * np.nan_to_num(X[:, 1])
        + 1.2 * np.nan_to_num(X[:, 0]) * np.nan_to_num(X[:, 2])
        + rng.normal(0, 0.2, size=n)
    )
    w = rng.uniform(0.5, 2.0, size=n)

    kwargs = {
        "max_bins": 64,
        "max_interaction_bins": 16,
        "outer_bags": 4,
        "max_rounds": 80,
        "max_interaction_rounds": 40,
        "early_stopping_rounds": 20,
        "learning_rate": 0.05,
        "interactions": 2,
        "categorical_features": [4],
        "monotone_constraints": [1, 0, 0, 0, 0, 0],
        "random_state": 17,
    }
    m_cpu = falcata.EBMRegressor(device="cpu", **kwargs).fit(X, y, sample_weight=w)
    m_mtl = falcata.EBMRegressor(device=device, **kwargs).fit(X, y, sample_weight=w)

    p_cpu = m_cpu.predict(X)
    p_mtl = m_mtl.predict(X)
    corr = float(np.corrcoef(p_cpu, p_mtl)[0, 1])
    assert corr > 0.995, f"EBM regression Metal vs CPU correlation too low: {corr}"
    assert float(np.mean((p_mtl - y) ** 2)) < float(np.var(y)) * 0.25

    # Cross-device predict & explain_local exact parity
    p_mtl_on_cpu = m_mtl.predict(X, device="cpu")
    np.testing.assert_allclose(p_mtl, p_mtl_on_cpu, rtol=1e-4, atol=1e-4)

    loc_mtl = m_mtl.explain_local(X, device="metal")
    loc_cpu = m_mtl.explain_local(X, device="cpu")
    np.testing.assert_allclose(loc_mtl["contributions"], loc_cpu["contributions"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(loc_mtl["raw_scores"], p_mtl, rtol=1e-4, atol=1e-4)

    # Verify monotone constraint respected on feature 0 finite bins
    g_mtl = m_mtl.explain_global()
    f0_scores = np.asarray(g_mtl["terms"][0]["scores"], dtype=np.float64)[:-1]
    assert np.all(np.diff(f0_scores) >= -1e-5)

    # Save/load roundtrip
    path = tmp_path / "ebm_reg.ebm"
    m_mtl.save_model(path)
    loaded = falcata.EBMRegressor.load_model(path, device="metal")
    np.testing.assert_allclose(loaded.predict(X), p_mtl, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("n_classes", [2, 3])
def test_ebm_classifier_metal_parity(n_classes):
    rng = np.random.default_rng(100 + n_classes)
    n, p = 700, 5
    X = rng.normal(size=(n, p)).astype(np.float32)
    if n_classes == 2:
        logits = 1.5 * X[:, 0] - 1.2 * X[:, 1] + 0.8 * X[:, 0] * X[:, 2]
        y = (logits > 0).astype(np.int64)
    else:
        scores = np.column_stack([1.5 * X[:, 0], 1.5 * X[:, 1], -1.0 * (X[:, 0] + X[:, 1]) + X[:, 2]])
        y = np.argmax(scores, axis=1).astype(np.int64)

    kwargs = {
        "max_bins": 64,
        "outer_bags": 4,
        "max_rounds": 60,
        "max_interaction_rounds": 30,
        "interactions": [(0, 2)] if n_classes == 2 else 1,
        "learning_rate": 0.05,
        "random_state": 99,
    }
    clf_cpu = falcata.EBMClassifier(device="cpu", **kwargs).fit(X, y)
    clf_mtl = falcata.EBMClassifier(device="metal", **kwargs).fit(X, y)

    prob_cpu = clf_cpu.predict_proba(X)
    prob_mtl = clf_mtl.predict_proba(X)
    assert prob_mtl.shape == (n, n_classes)
    np.testing.assert_allclose(prob_mtl.sum(axis=1), 1.0, atol=1e-5)
    assert float(np.mean(np.abs(prob_mtl - prob_cpu))) < 0.03
    assert float(np.mean(clf_mtl.predict(X) == y)) > 0.80


# ---------------------------------------------------------------------------
# 3. RandomSurvivalForest
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("criterion", ["logrank", "logrank_score", "breslow"])
@pytest.mark.parametrize("device", ["metal", "auto"])
def test_random_survival_forest_metal_parity_and_roundtrip(criterion, device, tmp_path):
    rng = np.random.default_rng(314)
    n, p = 500, 8
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[rng.random((n, p)) < 0.04] = np.nan
    lin = 1.1 * np.nan_to_num(X[:, 0]) - 0.9 * np.nan_to_num(X[:, 1])
    time = rng.exponential(scale=np.exp(-lin))
    censor = rng.exponential(scale=2.5, size=n)
    obs_time = np.minimum(time, censor) + 1e-3
    event = (time <= censor).astype(np.uint8)

    kwargs = {
        "n_estimators": 40,
        "max_depth": 6,
        "max_leaves": 16,
        "min_samples_leaf": 8,
        "min_events_leaf": 2,
        "criterion": criterion,
        "honest": criterion == "logrank",
        "oob_score": criterion == "logrank",
        "random_state": 55,
    }
    rsf_cpu = falcata.RandomSurvivalForest(device="cpu", **kwargs).fit(X, obs_time, event)
    rsf_mtl = falcata.RandomSurvivalForest(device=device, **kwargs).fit(X, obs_time, event)

    risk_cpu = rsf_cpu.predict(X)
    risk_mtl = rsf_mtl.predict(X)
    corr = float(np.corrcoef(risk_cpu, risk_mtl)[0, 1])
    assert corr > 0.99, f"RSF ({criterion}) Metal vs CPU risk correlation too low: {corr}"

    # Exact cross-device inference parity
    np.testing.assert_allclose(rsf_mtl.predict(X, device="cpu"), risk_mtl, rtol=1e-5, atol=1e-5)

    chf_mtl = rsf_mtl.predict_cumulative_hazard_function(X)
    chf_cpu_eval = rsf_mtl.predict_cumulative_hazard_function(X, device="cpu")
    np.testing.assert_allclose(chf_mtl, chf_cpu_eval, rtol=1e-5, atol=1e-5)
    assert np.all(chf_mtl >= -1e-7)
    assert np.all(np.diff(chf_mtl, axis=1) >= -1e-6)

    surv_mtl = rsf_mtl.predict_survival_function(X)
    surv_cpu_eval = rsf_mtl.predict_survival_function(X, device="cpu")
    np.testing.assert_allclose(surv_mtl, surv_cpu_eval, rtol=1e-5, atol=1e-5)
    assert np.all((surv_mtl >= -1e-6) & (surv_mtl <= 1.0 + 1e-6))
    assert np.all(np.diff(surv_mtl, axis=1) <= 1e-6)

    c_idx = falcata.concordance_index(obs_time, event, risk_mtl)
    assert c_idx > 0.72

    if criterion == "logrank" and device == "metal":
        path = tmp_path / "rsf.flsf"
        rsf_mtl.save_model(path)
        loaded = falcata.RandomSurvivalForest.load_model(path, device="metal")
        np.testing.assert_allclose(loaded.predict(X), risk_mtl, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. CausalForest & UpliftForest
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("orthogonalize", [False, True])
@pytest.mark.parametrize("device_type", ["metal", "auto"])
def test_causal_forest_metal_parity_and_roundtrip(orthogonalize, device_type, tmp_path):
    rng = np.random.default_rng(2026)
    n, p = 600, 6
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[rng.random((n, p)) < 0.02] = np.nan
    x0 = np.nan_to_num(X[:, 0])
    x1 = np.nan_to_num(X[:, 1])
    prop = 1.0 / (1.0 + np.exp(-0.5 * x0))
    W = (rng.random(n) < prop).astype(np.float64)
    true_tau = 1.5 + 2.0 * (x0 > 0.0).astype(np.float64)
    Y = 0.8 * x1 + true_tau * W + rng.normal(0, 0.3, size=n)

    kwargs = {
        "n_estimators": 60,
        "max_depth": 5,
        "max_leaves": 16,
        "min_samples_leaf": 8,
        "min_treatment_leaf": 3,
        "honest": True,
        "orthogonalize": orthogonalize,
        "nuisance_folds": 3,
        "nuisance_params": {"num_boost_round": 25},
        "ci_group_size": 2,
        "seed": 88,
    }
    cf_cpu = falcata.CausalForest(device_type="cpu", **kwargs).fit(X, Y, W)
    cf_mtl = falcata.CausalForest(device_type=device_type, **kwargs).fit(X, Y, W)

    cate_cpu, std_cpu = cf_cpu.predict(X, return_std=True)
    cate_mtl, std_mtl = cf_mtl.predict(X, return_std=True)
    corr = float(np.corrcoef(cate_cpu, cate_mtl)[0, 1])
    assert corr > 0.95, f"CausalForest Metal vs CPU CATE corr={corr}"
    assert np.all(np.isfinite(cate_mtl))
    assert np.all(np.isfinite(std_mtl))
    assert np.all(std_mtl >= 0.0)

    # Cross-device inference exact parity on same fitted model
    cate_on_cpu, std_on_cpu = cf_mtl.predict(X, return_std=True, device="cpu")
    np.testing.assert_allclose(cate_mtl, cate_on_cpu, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(std_mtl, std_on_cpu, rtol=1e-10, atol=1e-10)

    # Intervals & ATE parity
    c_i, lo_i, hi_i = cf_mtl.predict_interval(X, alpha=0.05)
    assert np.all(lo_i <= c_i + 1e-12)
    assert np.all(c_i <= hi_i + 1e-12)
    ate_m, lo_m, hi_m = cf_mtl.ate(X)
    ate_c, lo_c, hi_c = cf_mtl.ate(X, device="cpu")
    assert abs(ate_m - ate_c) < 1e-10
    assert abs(lo_m - lo_c) < 1e-10
    assert abs(hi_m - hi_c) < 1e-10
    assert 1.5 < ate_m < 3.5

    if not orthogonalize and device_type == "metal":
        path = tmp_path / "cf.flcf"
        cf_mtl.save(path)
        loaded = falcata.CausalForest.load(path)
        loaded.device_type = "metal"
        np.testing.assert_allclose(loaded.predict(X), cate_mtl, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("criterion", ["kl", "euclidean", "chi_squared"])
def test_uplift_forest_metal_criteria(criterion):
    rng = np.random.default_rng(77)
    n, p = 500, 5
    X = rng.normal(size=(n, p)).astype(np.float32)
    W = rng.integers(0, 2, size=n).astype(np.float64)
    p_y = 1.0 / (1.0 + np.exp(-(0.5 * X[:, 0] + (1.2 * (X[:, 1] > 0) - 0.3) * W)))
    Y = (rng.random(n) < p_y).astype(np.float64)

    uf_cpu = falcata.UpliftForest(n_estimators=40, max_depth=5, criterion=criterion, device_type="cpu", seed=11).fit(
        X, Y, W
    )
    uf_mtl = falcata.UpliftForest(n_estimators=40, max_depth=5, criterion=criterion, device_type="metal", seed=11).fit(
        X, Y, W
    )
    np.testing.assert_allclose(uf_mtl.predict(X), uf_cpu.predict(X), rtol=5e-2, atol=5e-2)


# ---------------------------------------------------------------------------
# 5. CatSetForest
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("objective", "boosting_type"),
    [
        ("regression", "gbdt"),
        ("binary", "gbdt"),
        ("multiclass", "gbdt"),
        ("regression", "rf"),
    ],
)
@pytest.mark.parametrize("device", ["metal", "auto"])
def test_catset_forest_metal_exact_parity_and_roundtrip(objective, boosting_type, device, tmp_path):
    rng = np.random.default_rng(512)
    n = 400
    X_num = rng.normal(size=(n, 4)).astype(np.float32)
    X_num[rng.random((n, 4)) < 0.05] = np.nan

    vocab = [f"tok_{k}" for k in range(25)]
    sets_a = []
    sets_b = []
    sig = np.zeros(n, dtype=np.float64)
    for i in range(n):
        k1 = int(rng.integers(0, 5))
        s1 = [vocab[int(t)] for t in rng.choice(25, size=k1, replace=False)] if k1 > 0 else []
        k2 = int(rng.integers(1, 4))
        s2 = [int(t) for t in rng.choice(15, size=k2, replace=False)]
        sets_a.append(s1)
        sets_b.append(s2)
        if "tok_0" in s1 or "tok_1" in s1:
            sig[i] += 1.5
        if 2 in s2 or 3 in s2:
            sig[i] -= 1.2
    sig += 0.7 * np.nan_to_num(X_num[:, 0])

    if objective == "regression":
        y = sig + rng.normal(0, 0.2, size=n)
    elif objective == "binary":
        y = (sig > np.median(sig)).astype(np.float64)
    else:
        q1, q2 = np.quantile(sig, [0.33, 0.67])
        y = np.where(sig < q1, 0, np.where(sig < q2, 1, 2)).astype(np.float64)

    kwargs = {
        "objective": objective,
        "boosting_type": boosting_type,
        "n_estimators": 25,
        "max_depth": 4,
        "max_leaves": 12,
        "min_samples_leaf": 4,
        "learning_rate": 0.1,
        "random_state": 33,
    }
    m_cpu = falcata.CatSetForest(device="cpu", **kwargs).fit([sets_a, sets_b], y, X_num=X_num)
    m_mtl = falcata.CatSetForest(device=device, **kwargs).fit([sets_a, sets_b], y, X_num=X_num)

    p_cpu = m_cpu.predict([sets_a, sets_b], X_num=X_num)
    p_mtl = m_mtl.predict([sets_a, sets_b], X_num=X_num)
    # 64-bit integer atomic histograms give exact parity!
    np.testing.assert_allclose(p_mtl, p_cpu, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(m_mtl.feature_importances_, m_cpu.feature_importances_, rtol=1e-6, atol=1e-6)
    if float(np.sum(m_mtl.feature_importances_)) > 0.0:
        assert abs(float(np.sum(m_mtl.feature_importances_)) - 1.0) < 1e-6

    # Cross-device inference parity
    np.testing.assert_allclose(
        m_mtl.predict([sets_a, sets_b], X_num=X_num, device="cpu"),
        p_mtl,
        rtol=1e-6,
        atol=1e-6,
    )

    if objective == "regression" and boosting_type == "gbdt" and device == "metal":
        path = tmp_path / "catset.flcs"
        m_mtl.save_model(path)
        loaded = falcata.CatSetForest.load_model(path, device="metal")
        np.testing.assert_allclose(loaded.predict([sets_a, sets_b], X_num=X_num), p_mtl, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 6. ObliquePool
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rank_gauss", [False, True, "auto"])
@pytest.mark.parametrize(
    ("in_dtype", "out_dtype"),
    [
        (np.float32, np.float32),
        (np.float64, np.float64),
        (np.int32, np.float32),
        (np.float16, np.float32),
    ],
)
@pytest.mark.parametrize("device", ["metal", "auto"])
def test_oblique_pool_metal_parity_and_roundtrip(rank_gauss, in_dtype, out_dtype, device, tmp_path):
    rng = np.random.default_rng(909)
    X = rng.normal(0.0, 10.0, size=(500, 24))
    if np.issubdtype(in_dtype, np.floating):
        X = X.astype(in_dtype)
        X[rng.random(X.shape) < 0.04] = np.nan
    else:
        X = np.round(X).astype(in_dtype)

    pool = falcata.ObliquePool(num_projections=64, density=3, seed=19, rank_gauss=rank_gauss)
    pool.fit(X)

    out_cpu = pool.transform(X, dtype=out_dtype, device="cpu")
    out_mtl = pool.transform(X, dtype=out_dtype, device=device)
    assert out_mtl.dtype == np.dtype(out_dtype)
    assert out_mtl.shape == out_cpu.shape
    np.testing.assert_allclose(out_mtl, out_cpu, rtol=1e-5, atol=1e-5, equal_nan=True)

    # Fortran-order & sliced non-contiguous input
    X_f = np.asfortranarray(X)[::2]
    np.testing.assert_allclose(
        pool.transform(X_f, dtype=out_dtype, device=device),
        pool.transform(X_f, dtype=out_dtype, device="cpu"),
        rtol=1e-5,
        atol=1e-5,
        equal_nan=True,
    )

    if rank_gauss is True and in_dtype == np.float32 and device == "metal":
        path = tmp_path / "oblique_pool.json"
        pool.save(path)
        loaded = falcata.ObliquePool.load(path)
        np.testing.assert_allclose(
            loaded.transform(X, dtype=out_dtype, device="metal"),
            out_mtl,
            rtol=1e-6,
            atol=1e-6,
            equal_nan=True,
        )


def test_ebm_small_scale_targets_and_boundary_edges():
    """Regression test: small-scale targets (~1e-4) must not stall early stopping,
    and float32 bin-edge boundary rounding must match CPU upper_bound exactly."""
    rng = np.random.default_rng(777)
    n, p = 600, 4
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(0.0, 0.1, size=n)) * 1e-4

    kwargs = {
        "max_bins": 32,
        "outer_bags": 4,
        "max_rounds": 80,
        "early_stopping_rounds": 15,
        "learning_rate": 0.05,
        "interactions": 0,
        "random_state": 11,
    }
    m_cpu = falcata.EBMRegressor(device="cpu", **kwargs).fit(X, y)
    m_mtl = falcata.EBMRegressor(device="metal", **kwargs).fit(X, y)
    p_cpu = m_cpu.predict(X)
    p_mtl = m_mtl.predict(X)
    # Must learn signal (not intercept-only) and match CPU closely
    assert float(np.std(p_mtl)) > 1e-4
    assert float(np.corrcoef(p_cpu, p_mtl)[0, 1]) > 0.99
    # Exact cross-device inference parity including all bin-edge boundaries
    np.testing.assert_allclose(m_mtl.predict(X, device="metal"), m_mtl.predict(X, device="cpu"), rtol=1e-5, atol=1e-9)


def test_ebm_large_offset_regression_target_resolution():
    """Regression test: targets with huge offset and small variation (1e8 +/- signal)
    must not lose precision in float32 staging during Metal training or prediction."""
    rng = np.random.default_rng(1234)
    n, p = 700, 4
    X = rng.normal(size=(n, p)).astype(np.float32)
    signal = (1.5 * X[:, 0] - 1.0 * X[:, 1] + 0.8 * X[:, 0] * X[:, 2]).astype(np.float64)
    y = 1e8 + signal + rng.normal(0.0, 0.1, size=n)

    kwargs = {
        "max_bins": 32,
        "max_interaction_bins": 12,
        "outer_bags": 4,
        "max_rounds": 80,
        "max_interaction_rounds": 30,
        "early_stopping_rounds": 20,
        "learning_rate": 0.05,
        "interactions": 1,
        "random_state": 29,
    }
    m_cpu = falcata.EBMRegressor(device="cpu", **kwargs).fit(X, y)
    m_mtl = falcata.EBMRegressor(device="metal", **kwargs).fit(X, y)

    p_cpu = m_cpu.predict(X)
    p_mtl = m_mtl.predict(X)
    # Variation around 1e8 must be learned and match CPU closely
    assert float(np.std(p_mtl - 1e8)) > 1.0
    assert float(np.corrcoef(p_cpu - 1e8, p_mtl - 1e8)[0, 1]) > 0.995
    assert float(np.mean((p_mtl - y) ** 2)) < float(np.var(y - 1e8)) * 0.15
    # Exact cross-device prediction parity preserving double-precision intercept
    np.testing.assert_allclose(p_mtl - 1e8, m_mtl.predict(X, device="cpu") - 1e8, rtol=1e-5, atol=1e-4)


def test_oblique_pool_cuda_on_numpy_raises():
    rng = np.random.default_rng(13)
    X = rng.normal(size=(64, 8)).astype(np.float32)
    pool = falcata.ObliquePool(num_projections=8, density=2, seed=5).fit(X)
    with pytest.raises(ValueError, match="CUDA device array"):
        pool.transform(X, device="cuda")
