# coding: utf-8
"""Tests for Native C++ Conformal Prediction (Split, Normalized, CQR, CV+/Jackknife+, NexCP, LAC/APS/RAPS)."""

import os
import pickle

import numpy as np
import pytest

import falcata as flc

skip_unless_cuda = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="CUDA tests require TASK=cuda",
)


def _make_heteroscedastic_regression(n=3000, seed=42):
    """Regression dataset with strong heteroscedastic noise sigma(x) = 0.2 + 1.5 * |x0|."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 6)).astype(np.float32)
    sigma = 0.2 + 1.5 * np.abs(X[:, 0])
    y = (1.5 * np.sin(X[:, 0]) + 0.8 * X[:, 1] - 0.5 * X[:, 2] + sigma * rng.standard_normal(n)).astype(np.float32)
    return X, y, sigma


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
def test_split_and_normalized_conformal_regression(device):
    """Split and Normalized (rmse_with_uncertainty + virtual_ensemble) conformal intervals hit nominal coverage."""
    X, y, _ = _make_heteroscedastic_regression(n=3000, seed=7)
    X_tr, y_tr = X[:1200], y[:1200]
    X_cal, y_cal = X[1200:2100], y[1200:2100]
    X_te, y_te = X[2100:], y[2100:]

    # 1. Split conformal
    bst = flc.train(
        {"objective": "regression", "device_type": device, "num_leaves": 15, "learning_rate": 0.08, "verbosity": -1},
        flc.Dataset(X_tr, label=y_tr, params={"device_type": device}),
        num_boost_round=40,
    )
    cp_split = flc.ConformalRegressor(bst, method="split").calibrate(X_cal, y_cal)
    y_pred, iv_split = cp_split.predict_interval(X_te, alpha=0.1)
    assert y_pred.shape == (len(X_te),)
    assert iv_split.shape == (len(X_te), 2)
    assert np.all(iv_split[:, 0] <= iv_split[:, 1])
    m_split = flc.conformal_regression_metrics(y_te, iv_split, alpha=0.1)
    assert 0.86 <= m_split["coverage"] <= 0.94

    # Multiple alphas on the same calibrated object without refitting (95% wider than 80%)
    _, iv_80 = cp_split.predict_interval(X_te, alpha=0.2)
    _, iv_95 = cp_split.predict_interval(X_te, alpha=0.05)
    assert np.mean(iv_95[:, 1] - iv_95[:, 0]) > np.mean(iv_80[:, 1] - iv_80[:, 0])

    # 2. Normalized conformal with rmse_with_uncertainty (adaptive width beats split on heteroscedastic data!)
    bst_uq = flc.train(
        {
            "objective": "rmse_with_uncertainty",
            "device_type": device,
            "num_leaves": 15,
            "learning_rate": 0.06,
            "verbosity": -1,
        },
        flc.Dataset(X_tr, label=y_tr, params={"device_type": device}),
        num_boost_round=50,
    )
    cp_norm = flc.ConformalRegressor(bst_uq, method="normalized").calibrate(X_cal, y_cal)
    _, iv_norm = cp_norm.predict_interval(X_te, alpha=0.1)
    m_norm = flc.conformal_regression_metrics(y_te, iv_norm, alpha=0.1)
    assert 0.86 <= m_norm["coverage"] <= 0.95
    # Adaptive normalized intervals vary in width and beat constant-width split Winkler score
    widths_norm = iv_norm[:, 1] - iv_norm[:, 0]
    assert np.std(widths_norm) > 0.2
    assert m_norm["winkler_score"] < m_split["winkler_score"]

    # 3. Normalized conformal with virtual ensemble sigma
    cp_ve = flc.ConformalRegressor(
        bst, method="normalized", sigma_source="virtual_ensemble", virtual_ensembles_count=8
    ).calibrate(X_cal, y_cal)
    _, iv_ve = cp_ve.predict_interval(X_te, alpha=0.1)
    m_ve = flc.conformal_regression_metrics(y_te, iv_ve, alpha=0.1)
    assert 0.85 <= m_ve["coverage"] <= 0.95

    # Pickle round-trip
    rt = pickle.loads(pickle.dumps(cp_norm))
    _, iv_rt = rt.predict_interval(X_te, alpha=0.1)
    np.testing.assert_allclose(iv_rt, iv_norm, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
@pytest.mark.parametrize("method", ["cqr", "cqr_r"])
def test_cqr_with_multi_quantile(device, method):
    """CQR and CQR-r pair directly with Falcata multi_quantile (and GPU vector_leaf) and achieve adaptive coverage."""
    X, y, _ = _make_heteroscedastic_regression(n=3000, seed=19)
    X_tr, y_tr = X[:1200], y[:1200]
    X_cal, y_cal = X[1200:2100], y[1200:2100]
    X_te, y_te = X[2100:], y[2100:]

    params = {
        "objective": "multi_quantile",
        "quantile_alpha": [0.05, 0.5, 0.95],
        "quantile_non_crossing": True,
        "device_type": device,
        "num_leaves": 15,
        "learning_rate": 0.08,
        "verbosity": -1,
    }
    if device == "cuda":
        params["tree_mode"] = "vector_leaf"

    bst_mq = flc.train(params, flc.Dataset(X_tr, label=y_tr, params={"device_type": device}), num_boost_round=50)
    cp = flc.ConformalRegressor(bst_mq, method=method).calibrate(X_cal, y_cal)
    y_med, iv = cp.predict_interval(X_te, alpha=0.1)
    assert y_med.shape == (len(X_te),)
    m = flc.conformal_regression_metrics(y_te, iv, alpha=0.1)
    assert 0.86 <= m["coverage"] <= 0.95
    # Verify adaptive widths correlate positively with true noise scale |X_te[:, 0]|
    widths = iv[:, 1] - iv[:, 0]
    corr = float(np.corrcoef(widths, np.abs(X_te[:, 0]))[0, 1])
    assert corr > 0.5, f"Expected adaptive CQR width to track heteroscedastic noise, got corr={corr:.3f}"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
def test_cv_plus_and_cqr_cv_plus_all_folds(device):
    """Exact CV+ and CQR-CV+ built on Falcata's all-folds CV (batched GPU CV when eligible) achieve coverage and pickle cleanly."""
    X, y, _ = _make_heteroscedastic_regression(n=2000, seed=31)
    X_tr, y_tr = X[:1200], y[:1200]
    X_te, y_te = X[1200:], y[1200:]

    # 1. Standard CV+ using flc.cv on a fresh Dataset WITHOUT explicit Dataset params (verifies fit_cv doesn't construct prematurely!)
    dtr = flc.Dataset(X_tr, label=y_tr)
    cp_cv = flc.ConformalRegressor(method="cv_plus").fit_cv(
        {"objective": "regression", "device_type": device, "num_leaves": 15, "learning_rate": 0.08, "verbosity": -1},
        dtr,
        num_boost_round=35,
        nfold=5,
        seed=11,
        batched="auto",
    )
    y_pred, iv_cv = cp_cv.predict_interval(X_te, alpha=0.1)
    assert y_pred.shape == (len(X_te),)
    m_cv = flc.conformal_regression_metrics(y_te, iv_cv, alpha=0.1)
    assert 0.86 <= m_cv["coverage"] <= 0.95

    # Pickle round-trip preserves exact CV+ intervals
    rt_cv = pickle.loads(pickle.dumps(cp_cv))
    _, iv_rt = rt_cv.predict_interval(X_te, alpha=0.1)
    np.testing.assert_allclose(iv_rt, iv_cv, rtol=0.0, atol=0.0)

    # 2. CQR-CV+ with multi_quantile
    dtr_mq = flc.Dataset(X_tr, label=y_tr, params={"device_type": device})
    cp_cqr_cv = flc.ConformalRegressor(method="cqr_cv_plus").fit_cv(
        {
            "objective": "multi_quantile",
            "quantile_alpha": [0.05, 0.95],
            "quantile_non_crossing": True,
            "device_type": device,
            "num_leaves": 15,
            "learning_rate": 0.08,
            "verbosity": -1,
        },
        dtr_mq,
        num_boost_round=35,
        nfold=5,
        seed=13,
        batched=False,
    )
    _, iv_cqr_cv = cp_cqr_cv.predict_interval(X_te, alpha=0.1)
    m_cqr_cv = flc.conformal_regression_metrics(y_te, iv_cqr_cv, alpha=0.1)
    assert 0.86 <= m_cqr_cv["coverage"] <= 0.95
    assert m_cqr_cv["winkler_score"] < m_cv["winkler_score"]


def test_nexcp_temporal_drift_and_group_coverage():
    """NexCP exponential decay adapts faster than unweighted split conformal under variance drift across eras."""
    rng = np.random.default_rng(101)
    # 20 temporal eras: noise std grows smoothly from 0.2 in early eras to 2.0 in late eras
    n_cal = 1000
    t_cal = np.linspace(0.0, 1.0, n_cal)
    y_cal = (0.2 + 1.8 * t_cal) * rng.standard_normal(n_cal)
    pred_cal = np.zeros(n_cal)

    n_te = 1000
    y_te = 2.0 * rng.standard_normal(n_te)
    pred_te = np.zeros(n_te)
    eras_te = np.repeat(np.arange(4, dtype=np.int32), n_te // 4)

    cp_unw = flc.ConformalRegressor(method="split").calibrate_predictions(y_cal, pred_cal)
    cp_nex = flc.ConformalRegressor(method="split").calibrate_predictions(y_cal, pred_cal, decay=0.992)

    iv_unw = cp_unw.predict_interval_from_predictions(pred_te, alpha=0.1)
    iv_nex = cp_nex.predict_interval_from_predictions(pred_te, alpha=0.1)
    cov_unw = flc.conformal_regression_metrics(y_te, iv_unw, alpha=0.1)["coverage"]
    cov_nex = flc.conformal_regression_metrics(y_te, iv_nex, alpha=0.1)["coverage"]
    # Unweighted under-covers heavily because early low-noise eras dilute the quantile; NexCP recovers ~90%!
    assert cov_nex > cov_unw + 0.08
    assert cov_nex >= 0.85

    grp = flc.conformal_group_coverage(y_te, iv_nex, eras_te, alpha=0.1)
    assert set(grp.keys()) == {0, 1, 2, 3}
    for k in range(4):
        assert grp[k]["count"] == 250
        assert 0.0 <= grp[k]["coverage"] <= 1.0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
@pytest.mark.parametrize("method", ["lac", "aps", "raps"])
def test_conformal_classifier_multiclass_and_binary(device, method):
    """ConformalClassifier supports multiclass and binary Boosters across LAC, APS, and RAPS."""
    rng = np.random.default_rng(73)
    n = 3000
    X = rng.standard_normal((n, 6)).astype(np.float32)
    logits = np.column_stack(
        [
            1.4 * X[:, 0] + 0.5 * X[:, 1],
            -1.2 * X[:, 0] + 1.0 * X[:, 2],
            0.8 * X[:, 1] - 1.1 * X[:, 2],
            -0.6 * X[:, 0] - 0.7 * X[:, 1] + 0.9 * X[:, 3],
        ]
    )
    probs_true = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs_true /= probs_true.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(4, p=p) for p in probs_true], dtype=np.int32)

    X_tr, y_tr = X[:1200], y[:1200]
    X_cal, y_cal = X[1200:2100], y[1200:2100]
    X_te, y_te = X[2100:], y[2100:]

    bst = flc.train(
        {
            "objective": "multiclass",
            "num_class": 4,
            "device_type": device,
            "num_leaves": 15,
            "learning_rate": 0.1,
            "verbosity": -1,
        },
        flc.Dataset(X_tr, label=y_tr, params={"device_type": device}),
        num_boost_round=30,
    )
    cc = flc.ConformalClassifier(
        bst,
        method=method,
        lambda_reg=0.05,
        k_reg=1,
        randomized=(method != "lac"),
        allow_empty_sets=True,
        seed=42,
    ).calibrate(X_cal, y_cal)
    probs_te, sets_te = cc.predict_sets(X_te, alpha=0.1)
    assert probs_te.shape == (len(X_te), 4)
    assert sets_te.shape == (len(X_te), 4)
    assert sets_te.dtype == np.bool_
    m = flc.conformal_classification_metrics(y_te, sets_te)
    assert 0.86 <= m["coverage"] <= 0.95
    assert 1.0 <= m["mean_set_size"] <= 3.5

    # allow_empty_sets=False guarantees zero empty sets even at aggressive alpha=0.6
    cc_no_empty = flc.ConformalClassifier(bst, method=method, allow_empty_sets=False, randomized=False).calibrate(
        X_cal, y_cal
    )
    _, sets_ne = cc_no_empty.predict_sets(X_te, alpha=0.6)
    assert flc.conformal_classification_metrics(y_te, sets_ne)["empty_rate"] == 0.0

    # Binary 1-D probability expansion
    if method == "aps":
        y_bin = (y == 0).astype(np.int32)
        bst_bin = flc.train(
            {"objective": "binary", "device_type": device, "num_leaves": 15, "verbosity": -1},
            flc.Dataset(X_tr, label=y_bin[:1200], params={"device_type": device}),
            num_boost_round=25,
        )
        cc_bin = flc.ConformalClassifier(bst_bin, method="aps", randomized=True, seed=9).calibrate(
            X_cal, y_bin[1200:2100]
        )
        p_bin, s_bin = cc_bin.predict_sets(X_te, alpha=0.1)
        assert p_bin.shape == (len(X_te), 2)
        assert s_bin.shape == (len(X_te), 2)
        mb = flc.conformal_classification_metrics(y_bin[2100:], s_bin)
        assert 0.86 <= mb["coverage"] <= 0.95


def test_conformal_edge_cases_and_validation():
    """Verify finite-sample +inf behavior when alpha < 1/(n+1) and strict error checks."""
    # n = 5, alpha = 0.1 -> ceil(0.9 * 6) = 6 > 5 -> +inf quantile and [-inf, +inf] interval!
    q = flc.conformal_quantile([1.0, 2.0, 3.0, 4.0, 5.0], alpha=0.1)
    assert np.isinf(q)
    assert q > 0

    cp = flc.ConformalRegressor(method="split").calibrate_predictions(np.arange(5, dtype=float), np.zeros(5))
    iv = cp.predict_interval_from_predictions(np.array([10.0, 20.0]), alpha=0.1)
    assert np.all(iv[:, 0] == -np.inf)
    assert np.all(iv[:, 1] == np.inf)

    # Validation errors
    with pytest.raises(flc.basic.FalcataError, match="alpha"):
        flc.conformal_quantile([1.0, 2.0], alpha=1.0)
    with pytest.raises(flc.basic.FalcataError, match="alpha"):
        flc.conformal_quantile([1.0, 2.0], alpha=0.0)
    with pytest.raises(flc.basic.FalcataError, match="non-finite"):
        flc.conformal_quantile([1.0, np.nan], alpha=0.1)
    with pytest.raises(ValueError, match="decay"):
        flc.conformal_quantile([1.0, 2.0], alpha=0.1, decay=1.5)
    with pytest.raises(ValueError, match="sample_weight"):
        flc.conformal_quantile([1.0, 2.0], alpha=0.1, sample_weight=[1.0, 1.0], decay=0.9)

    # C1 / H4 / H3: extreme test_weight, overflow total mass, uniform scale invariance, alpha=nextafter(0.5, 0)
    q_big_tw = flc.conformal_quantile([2.0, 3.0], alpha=0.1, test_weight=1e20)
    assert np.isinf(q_big_tw)
    assert q_big_tw > 0
    assert flc.conformal_quantile([1.0, 2.0], sample_weight=[5e307, 5e307], test_weight=1e308, alpha=0.5) == 2.0
    assert (
        flc.conformal_quantile(np.arange(1.0, 14.0), sample_weight=np.full(13, 0.1), test_weight=0.1, alpha=0.5) == 7.0
    )
    assert np.isinf(flc.conformal_quantile([1.0], alpha=float(np.nextafter(0.5, 0.0))))

    # C2 / H1(Claude): CQR-r overflowing quantile width raises FalcataError cleanly (never hangs!)
    cp_ovf = flc.ConformalRegressor(method="cqr_r_cv_plus", num_threads=1).calibrate_cv(
        [0.0, 0.0], [[0.0, 1.0], [0.0, 1.0]], [0, 1]
    )
    with pytest.raises(flc.basic.FalcataError, match="overflow"):
        cp_ovf.predict_interval_from_predictions([[-1e308, -1e308]], [[1e308, 1e308]], alpha=0.5)

    # M3: negative CQR quantile shrinking past empty collapses conservatively to zero-width [mid, mid]
    cp_shrink = flc.ConformalRegressor(method="cqr").calibrate_predictions([5.0] * 9, [0.0] * 9, [10.0] * 9)
    iv_shrink = cp_shrink.predict_interval_from_predictions([0.0], [1.0], alpha=0.1)
    assert iv_shrink[0, 0] == iv_shrink[0, 1]
    m_shrink = flc.conformal_regression_metrics([4.99], iv_shrink, alpha=0.1)
    assert m_shrink["mean_width"] == 0.0
    assert m_shrink["winkler_score"] >= 0.0

    # M2 / M5 / M6: reject non-finite predictions, invalid weights at calibration time, invalid probabilities
    with pytest.raises(flc.basic.FalcataError, match="non-finite"):
        cp.predict_interval_from_predictions([np.nan], alpha=0.5)
    with pytest.raises(flc.basic.FalcataError, match="weights"):
        flc.ConformalRegressor().calibrate_predictions([0.0], [0.0], sample_weight=[-1.0])
    with pytest.raises(flc.basic.FalcataError, match="test_weight"):
        flc.ConformalClassifier().calibrate_probs([0.3], [0], test_weight=-1.0)
    with pytest.raises(ValueError, match="non-finite"):
        flc.ConformalClassifier().calibrate_probs([np.inf], [0])
    with pytest.raises(flc.basic.FalcataError, match="out of \\[0, 1\\]|sum to"):
        flc.ConformalClassifier().calibrate_probs([[2.0, 3.0]], [0])

    # Snapshot calibration weights so caller mutation cannot corrupt calibrated state
    w_mut = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    cp_w = flc.ConformalRegressor(method="split").calibrate_predictions(
        np.arange(5, dtype=float), np.zeros(5), sample_weight=w_mut
    )
    q_before = cp_w.quantile(0.5)
    w_mut[:] = [100.0, 0.0, 0.0, 0.0, 0.0]
    assert cp_w.quantile(0.5) == q_before

    # M7: row_offset advances randomized APS stream for streaming single-row inference parity with batch
    probs_same = np.tile(np.array([[0.7, 0.3]], dtype=np.float64), (20, 1))
    cc_stream = flc.ConformalClassifier(method="aps", randomized=True, seed=17).calibrate_probs(
        probs_same, np.zeros(20, dtype=np.int32)
    )
    batch_sets = cc_stream.predict_sets_from_probs(probs_same, alpha=0.2)
    row_sets = np.vstack(
        [cc_stream.predict_sets_from_probs(probs_same[i : i + 1], alpha=0.2, row_offset=i) for i in range(20)]
    )
    np.testing.assert_array_equal(row_sets, batch_sets)

    # L4: conformal_group_coverage classifies uint8 binary masks as classification under task="auto"
    u8_sets = np.array([[1, 0], [0, 1], [1, 1], [1, 0]], dtype=np.uint8)
    grp_cls = flc.conformal_group_coverage([0, 1, 1, 0], u8_sets, [0, 0, 1, 1])
    assert "mean_set_size" in grp_cls[0]
    assert grp_cls[0]["coverage"] == 1.0


def test_fit_cv_dataset_params_fold_validation_atomic_refit_and_routing():
    """Verify fit_cv applies non-default Dataset params, rejects invalid/leaking folds, refits atomically, and checks Booster objectives."""
    X, y, _ = _make_heteroscedastic_regression(n=300, seed=55)

    # H2(Claude) / M1: fit_cv works on fresh Dataset with non-default max_bin & min_data_in_leaf
    cp = flc.ConformalRegressor(method="cv_plus").fit_cv(
        {"objective": "regression", "device_type": "cpu", "max_bin": 31, "min_data_in_leaf": 5, "verbosity": -1},
        flc.Dataset(X, label=y),
        num_boost_round=10,
        nfold=3,
        seed=4,
    )
    _, iv_before = cp.predict_interval(X[:10], alpha=0.1)
    assert np.all(np.isfinite(iv_before))

    # H2(Codex): reject leaking/overlapping/duplicate/float folds loudly
    all_idx = np.arange(len(y), dtype=np.int32)
    leaking_folds = [(all_idx, all_idx[:150]), (all_idx, all_idx[150:])]
    with pytest.raises(ValueError, match="overlap"):
        flc.ConformalRegressor(method="cv_plus").fit_cv(
            {"objective": "regression", "device_type": "cpu", "verbosity": -1},
            flc.Dataset(X, label=y),
            num_boost_round=3,
            folds=leaking_folds,
        )
    with pytest.raises(ValueError, match="nfold"):
        flc.ConformalRegressor(method="cv_plus").fit_cv(
            {"objective": "regression", "device_type": "cpu", "verbosity": -1},
            flc.Dataset(X, label=y),
            num_boost_round=3,
            nfold=1,
        )

    # H5: failed refit does NOT corrupt previous fitted model or calibration state
    with pytest.raises(flc.basic.FalcataError, match="weight"):
        cp.fit_cv(
            {"objective": "regression", "device_type": "cpu", "verbosity": -1},
            flc.Dataset(X, label=y + 100.0),
            num_boost_round=5,
            nfold=3,
            sample_weight=np.zeros(len(y)),
        )
    _, iv_after_fail = cp.predict_interval(X[:10], alpha=0.1)
    np.testing.assert_allclose(iv_after_fail, iv_before, rtol=0.0, atol=0.0)

    # M4: objective routing rejects multi_quantile under normalized and rmse_with_uncertainty under cqr
    bst_mq = flc.train(
        {
            "objective": "multi_quantile",
            "quantile_alpha": [0.95, 0.05],  # deliberately unsorted!
            "device_type": "cpu",
            "verbosity": -1,
        },
        flc.Dataset(X, label=y, params={"device_type": "cpu"}),
        num_boost_round=5,
    )
    with pytest.raises(ValueError, match="multi_quantile"):
        flc.ConformalRegressor(bst_mq, method="normalized").calibrate(X, y)
    # Unsorted quantile_alpha [0.95, 0.05] is automatically aligned by argmin/argmax!
    cp_unsorted = flc.ConformalRegressor(bst_mq, method="cqr").calibrate(X, y)
    _, iv_u = cp_unsorted.predict_interval(X[:20], alpha=0.1)
    assert np.all(iv_u[:, 0] <= iv_u[:, 1])

    bst_uq = flc.train(
        {"objective": "rmse_with_uncertainty", "device_type": "cpu", "verbosity": -1},
        flc.Dataset(X, label=y, params={"device_type": "cpu"}),
        num_boost_round=5,
    )
    with pytest.raises(ValueError, match="rmse_with_uncertainty"):
        flc.ConformalRegressor(bst_uq, method="cqr").calibrate(X, y)
