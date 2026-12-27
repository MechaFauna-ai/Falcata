# coding: utf-8
"""Tests for PR 19: native C++ multi-scale RFFKernelModel & CV-gated multiclass temperature calibration."""

import os
import pickle

import numpy as np
import pytest

import falcata as flc
from falcata.ensemble import (
    fit_multiclass_temperature_cv,
    select_multiclass_ensemble_weights_cv,
    select_multiclass_ensemble_weights_cv_calibrated,
)


def _multiclass_logloss(logits: np.ndarray, y: np.ndarray) -> float:
    z = logits - np.max(logits, axis=1, keepdims=True)
    log_p = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
    return float(-np.mean(log_p[np.arange(len(y)), y.astype(np.int64)]))


def test_rff_kernel_regression_accuracy_determinism_and_edge_cases():
    rng = np.random.default_rng(101)
    n_tr, n_te, d = 600, 200, 6
    X = rng.normal(size=(n_tr + n_te, d)).astype(np.float32)
    y = (
        2.0 * np.sin(X[:, 0])
        + 0.7 * (X[:, 1] ** 2)
        - 0.9 * X[:, 0] * X[:, 2]
        + 0.5 * X[:, 3]
        + rng.normal(scale=0.1, size=n_tr + n_te)
    )
    X_tr, X_te = X[:n_tr], X[n_tr:]
    y_tr, y_te = y[:n_tr], y[n_tr:]
    fids = np.arange(n_tr, dtype=np.int32) % 5

    m1 = flc.RFFKernelModel(task="regression", n_rff=256, seed=42).fit_cv(X_tr, y_tr, fids)
    m2 = flc.RFFKernelModel(task="regression", n_rff=256, seed=42).fit_cv(X_tr, y_tr, fids)

    assert m1.oof_ is not None
    assert m1.oof_.shape == (n_tr,)
    assert np.all(np.isfinite(m1.oof_))
    assert m1.best_lambda_ > 0.0
    p1 = m1.predict(X_te)
    p2 = m2.predict(X_te)
    np.testing.assert_array_equal(p1, p2)

    rmse = float(np.sqrt(np.mean((p1 - y_te) ** 2)))
    base_rmse = float(np.std(y_te))
    assert rmse < 0.25 * base_rmse, f"Expected strong smooth fit, got rmse={rmse:.4f} vs std={base_rmse:.4f}"

    # Empty prediction (0 rows) and single-row prediction work cleanly.
    p_empty = m1.predict(np.empty((0, d), dtype=np.float32))
    assert p_empty.shape == (0,)
    p_one = m1.predict(X_te[:1])
    np.testing.assert_allclose(p_one, p1[:1], rtol=1e-12, atol=1e-12)

    # Extreme outliers, NaN, and Inf at test time remain strictly finite and bounded.
    X_wild = X_te[:5].copy()
    X_wild[0, 0] = np.nan
    X_wild[1, 1] = np.inf
    X_wild[2, 2] = -np.inf
    X_wild[3, :] = 1e20
    X_wild[4, :] = -1e20
    p_wild = m1.predict(X_wild)
    assert np.all(np.isfinite(p_wild))
    assert np.all(np.abs(p_wild) < 1e4)

    # Constant + all-NaN columns and pickle round-trip.
    X_const = np.full((60, 3), 3.14, dtype=np.float32)
    X_const[:, 1] = np.nan
    y_c = np.linspace(0.0, 1.0, 60)
    mc = flc.RFFKernelModel(task="regression", n_rff=32, seed=7).fit_cv(X_const, y_c, np.arange(60, dtype=np.int32) % 3)
    assert np.all(np.isfinite(mc.oof_))
    assert np.all(np.isfinite(mc.predict(X_const)))

    restored = pickle.loads(pickle.dumps(m1))
    np.testing.assert_array_equal(restored.predict(X_te), p1)


def test_rff_kernel_binary_classification_and_validation():
    rng = np.random.default_rng(202)
    n_tr, n_te, d = 600, 250, 4
    X = rng.normal(size=(n_tr + n_te, d)).astype(np.float32)
    # Nonlinear radial decision boundary (circle / shell)
    r2 = X[:, 0] ** 2 + X[:, 1] ** 2 + 0.5 * X[:, 2] * X[:, 3]
    logits_true = 2.2 * (r2 - 1.8)
    probs_true = 1.0 / (1.0 + np.exp(-logits_true))
    y = (rng.uniform(size=n_tr + n_te) < probs_true).astype(np.float64)
    X_tr, X_te = X[:n_tr], X[n_tr:]
    y_tr, y_te = y[:n_tr], y[n_tr:]
    fids = np.arange(n_tr, dtype=np.int32) % 5

    clf = flc.RFFKernelModel(task="binary", n_rff=128, seed=11).fit_cv(X_tr, y_tr, fids)
    raw = clf.predict(X_te, raw_score=True)
    prob = clf.predict(X_te, raw_score=False)
    np.testing.assert_allclose(prob, 1.0 / (1.0 + np.exp(-raw)), rtol=1e-12, atol=1e-12)
    acc = float(np.mean((prob >= 0.5) == (y_te > 0.5)))
    assert acc > 0.80, f"Expected >80% accuracy on radial boundary, got {acc:.4f}"

    # Sample weights and all-same-class targets handled cleanly.
    sw = np.ones(n_tr, dtype=np.float64)
    sw[:50] = 0.0
    clf_sw = flc.RFFKernelModel(task="binary", n_rff=32, seed=11).fit_cv(X_tr, y_tr, fids, sample_weight=sw)
    assert np.all(np.isfinite(clf_sw.oof_))

    clf_const = flc.RFFKernelModel(task="binary", n_rff=32, seed=11).fit_cv(X_tr, np.zeros(n_tr), fids)
    assert np.all(np.isfinite(clf_const.oof_))
    assert np.all(clf_const.predict(X_te) < 0.05)

    # Validation errors.
    with pytest.raises(ValueError, match="n_rff"):
        flc.RFFKernelModel(n_rff=4)
    with pytest.raises(flc.basic.FalcataError, match="distinct folds"):
        flc.RFFKernelModel(n_rff=16).fit_cv(X_tr[:20], y_tr[:20], np.zeros(20, dtype=np.int32))
    y_nan = y_tr[:20].copy()
    y_nan[0] = np.nan
    with pytest.raises(flc.basic.FalcataError, match="non-finite"):
        flc.RFFKernelModel(n_rff=16).fit_cv(X_tr[:20], y_nan, np.arange(20, dtype=np.int32) % 2)
    with pytest.raises(ValueError, match="columns"):
        clf.predict(X_te[:, :2])


def test_multiclass_temperature_cv_calibration():
    rng = np.random.default_rng(303)
    n, c = 1200, 5
    true_z = rng.normal(scale=1.5, size=(n, c))
    ex = np.exp(true_z - np.max(true_z, axis=1, keepdims=True))
    p_true = ex / np.sum(ex, axis=1, keepdims=True)
    cdf = np.cumsum(p_true, axis=1)
    u = rng.uniform(size=(n, 1))
    y = np.argmax(u < cdf, axis=1).astype(np.int32)
    fids = np.arange(n, dtype=np.uint8) % 5

    # 1. Over-confident logits (scaled by 2.5x): temperature T should recover ~2.5 and drop logloss.
    z_over = 2.5 * true_z
    res_over = fit_multiclass_temperature_cv(z_over, y, fold_ids=fids)
    assert res_over["applied"] is True
    assert 2.0 < res_over["temperature"] < 3.2
    assert res_over["cal_cv_loss"] < res_over["raw_cv_loss"] - 0.1

    # 2. Under-confident logits (scaled by 0.4x): temperature T should recover ~0.4 and drop logloss.
    z_under = 0.4 * true_z
    res_under = fit_multiclass_temperature_cv(z_under, y, fold_ids=fids)
    assert res_under["applied"] is True
    assert 0.25 <= res_under["temperature"] < 0.6
    assert res_under["cal_cv_loss"] < res_under["raw_cv_loss"] - 0.1

    # 3. Shift-invariance at +1e8 (cancellation-free) and extreme finite spans [1e308, -1e308].
    res_shift = fit_multiclass_temperature_cv(z_over + 1e8, y, fold_ids=fids)
    assert res_shift["applied"] is True
    np.testing.assert_allclose(res_shift["temperature"], res_over["temperature"], rtol=1e-4, atol=1e-4)

    z_ext = z_over.copy()
    z_ext[0] = -1e308
    z_ext[0, y[0]] = 1e308
    res_ext = fit_multiclass_temperature_cv(z_ext, y, fold_ids=fids)
    assert res_ext["applied"] is True
    assert 2.0 < res_ext["temperature"] < 3.2

    # 4. Constant logits, single-fold guard, and fold_ids=None (never activates in-sample).
    res_zero = fit_multiclass_temperature_cv(np.zeros((100, c)), y[:100], fold_ids=fids[:100])
    assert res_zero["applied"] is False
    assert res_zero["temperature"] == 1.0
    res_1f = fit_multiclass_temperature_cv(z_over[:100], y[:100], fold_ids=np.zeros(100, dtype=np.uint8))
    assert res_1f["applied"] is False
    assert res_1f["temperature"] == 1.0
    res_none = fit_multiclass_temperature_cv(z_over[:100], y[:100], fold_ids=None)
    assert res_none["applied"] is False
    assert res_none["temperature"] == 1.0

    # 5. Calibrated multiclass selector on over-confident simplex ensemble strictly beats uncalibrated simplex.
    oof_mc = np.stack(
        [z_over + rng.normal(scale=0.2, size=(n, c)), z_over + rng.normal(scale=0.4, size=(n, c))],
        axis=1,
    )
    w_raw, cb_raw, _, cv_raw = select_multiclass_ensemble_weights_cv(oof_mc, y, simplex=True, fold_ids=fids)
    w_cal, cb_cal, _, cv_cal, temp, applied = select_multiclass_ensemble_weights_cv_calibrated(
        oof_mc, y, simplex=True, fold_ids=fids, calibrate_temperature=True
    )
    assert applied is True
    assert temp > 1.5
    assert cv_cal < cv_raw - 0.1
    np.testing.assert_allclose(w_cal * temp, w_raw, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cb_cal * temp, cb_raw, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_diverse_ensemble_rff_kernel_and_pruning(device_type):
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")

    rng = np.random.default_rng(404)
    n_tr, n_te, d = 400, 150, 5
    X = rng.normal(size=(n_tr + n_te, d)).astype(np.float32)
    # Very smooth continuous physics-like function where RFF kernel shines alongside trees.
    y = (
        2.5 * np.sin(X[:, 0] + 0.5 * X[:, 1])
        + 1.2 * np.cos(X[:, 2] - 0.7 * X[:, 3])
        + 0.4 * X[:, 4]
        + rng.normal(scale=0.08, size=n_tr + n_te)
    )
    X_tr, X_te = X[:n_tr], X[n_tr:]
    y_tr, y_te = y[:n_tr], y[n_tr:]

    is_cpu = device_type == "cpu"
    common = {
        "task": "regression",
        "preset": "fast",
        "nfold": 3,
        "num_boost_round": 40 if is_cpu else 80,
        "early_stopping_rounds": 15,
        "include_oblique": False,
        "include_linear_trees": False,
        "skewed_target": False,
        "base_params": {"num_threads": 2} if is_cpu else {},
        "device_type": device_type,
        "seed": 42,
    }
    de_tree = flc.DiverseEnsemble(rff_kernel=False, **common).fit(X_tr, y_tr)
    de_rff = flc.DiverseEnsemble(rff_kernel=True, rff_n_features=128, **common).fit(X_tr, y_tr)

    assert de_tree.rff_applied_ is False
    assert de_rff.rff_applied_ is True
    assert de_rff.rff_model_ is not None
    assert de_rff.rff_weight_ > 0.0
    assert any(row["name"] == "rff_kernel" and row["weight"] > 0.0 for row in de_rff.selected_summary())

    pred_tree = de_tree.predict(X_te)
    pred_rff = de_rff.predict(X_te)
    rmse_tree = float(np.sqrt(np.mean((pred_tree - y_te) ** 2)))
    rmse_rff = float(np.sqrt(np.mean((pred_rff - y_te) ** 2)))
    assert rmse_rff < rmse_tree, (
        f"Expected RFF blend to beat pure trees on smooth sin/cos: {rmse_rff:.4f} vs {rmse_tree:.4f}"
    )

    # to_booster() exports native FLCC v2 CompositeBoosting when RFF survived; compress() + pickle preserve exact predictions.
    bst_rff = de_rff.to_booster()
    assert bst_rff.is_composite is True
    assert bst_rff.composite_kind == "hybrid_additive"
    np.testing.assert_allclose(bst_rff.predict(X_te), pred_rff, rtol=1e-10, atol=1e-10)
    rff_bin = bst_rff.model_to_binary()
    assert rff_bin[:4] == b"FLCC"
    np.testing.assert_allclose(flc.Booster(model_bin=rff_bin).predict(X_te), pred_rff, rtol=1e-10, atol=1e-10)

    restored = pickle.loads(pickle.dumps(de_rff))
    np.testing.assert_allclose(restored.predict(X_te), pred_rff, rtol=1e-10, atol=1e-10)

    de_rff.compress("quickscorer")
    np.testing.assert_allclose(de_rff.predict(X_te), pred_rff, rtol=1e-6, atol=1e-6)
    restored_comp = pickle.loads(pickle.dumps(de_rff))
    np.testing.assert_allclose(restored_comp.predict(X_te), pred_rff, rtol=1e-6, atol=1e-6)


def test_diverse_ensemble_rff_pruned_allows_to_booster_and_binary_spaces():
    rng = np.random.default_rng(505)
    n_tr, n_te = 360, 120
    # Binary problem with non-unit sigmoid + prob/rank selector checks.
    X = rng.normal(size=(n_tr + n_te, 4)).astype(np.float32)
    z = 2.0 * (X[:, 0] ** 2 + X[:, 1] ** 2 - 1.5)
    y = (rng.uniform(size=n_tr + n_te) < 1.0 / (1.0 + np.exp(-z))).astype(np.int32)

    de = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        num_boost_round=30,
        early_stopping_rounds=10,
        include_oblique=False,
        include_linear_trees=False,
        rff_kernel=True,
        rff_n_features=64,
        base_params={"num_threads": 2, "sigmoid": 2.0},
        device_type="cpu",
        seed=42,
    ).fit(X[:n_tr], y[:n_tr])

    assert de.rff_applied_ is True
    p_raw = de.predict(X[n_tr:], raw_score=True)
    p_prob = de.predict(X[n_tr:], raw_score=False)
    np.testing.assert_allclose(p_prob, 1.0 / (1.0 + np.exp(-2.0 * p_raw)), rtol=1e-10, atol=1e-10)

    # Switch selector to prob space and rank space cleanly; compress() must reject non-raw spaces.
    de.select("prob_mean")
    p_prob_sel = de.predict(X[n_tr:], raw_score=False)
    assert np.all((p_prob_sel > 0.0) & (p_prob_sel < 1.0))
    with pytest.raises(flc.basic.FalcataError, match="space"):
        de.compress("quickscorer")

    de.select("rank_mean")
    p_rank = de.predict(X[n_tr:])
    assert np.all(np.isfinite(p_rank))
    with pytest.raises(flc.basic.FalcataError, match="space"):
        de.compress("quickscorer")

    # When selector="best" picks a tree family on a sharp step-function table, RFF is pruned
    # (rff_weight_ == 0.0) and to_booster() exports ONE flat pure-tree Booster!
    X_step = rng.uniform(-2.0, 2.0, size=(300, 3)).astype(np.float32)
    y_step = ((X_step[:, 0] > 0.0) ^ (X_step[:, 1] > 0.0)).astype(np.float64) * 5.0
    de_step = flc.DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold=3,
        num_boost_round=40,
        early_stopping_rounds=10,
        include_oblique=False,
        include_linear_trees=False,
        skewed_target=False,
        rff_kernel=True,
        rff_n_features=32,
        selector="best",
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=42,
    ).fit(X_step[:240], y_step[:240])
    assert de_step.rff_applied_ is True
    assert de_step.rff_weight_ == 0.0
    bst = de_step.to_booster()
    np.testing.assert_allclose(bst.predict(X_step[240:]), de_step.predict(X_step[240:]), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_diverse_ensemble_multiclass_temperature_single_booster(device_type):
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")
    rng = np.random.default_rng(606)
    n = 480
    X = rng.normal(size=(n, 6)).astype(np.float32)
    logits = np.column_stack(
        [
            2.0 * X[:, 0] + 0.8 * X[:, 1],
            -1.5 * X[:, 0] + 1.4 * X[:, 2],
            1.7 * X[:, 3] - 1.2 * X[:, 1],
            -1.0 * X[:, 2] - 1.5 * X[:, 3] + 0.9 * X[:, 4],
        ]
    )
    y = np.argmax(logits + rng.normal(scale=0.35, size=logits.shape), axis=1).astype(np.int32)
    is_cpu = device_type == "cpu"

    de = flc.DiverseEnsemble(
        task="multiclass",
        num_class=4,
        preset="fast",
        selector="nn_logistic_simplex",
        multiclass_temperature="auto",
        nfold=3,
        num_boost_round=40 if is_cpu else 80,
        early_stopping_rounds=15,
        include_oblique=False,
        base_params={"num_threads": 2} if is_cpu else {},
        device_type=device_type,
        seed=42,
    ).fit(X[:380], y[:380])

    assert 0.25 <= de.multiclass_temperature_ <= 4.0
    # Single flat native multiclass Booster must still match predict() bit-for-bit!
    bst = de.to_booster()
    np.testing.assert_allclose(bst.predict(X[380:]), de.predict(X[380:]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        bst.predict(X[380:], raw_score=True), de.predict(X[380:], raw_score=True), rtol=1e-5, atol=1e-5
    )

    # Disabling multiclass_temperature forces T == 1.0 and applied == False.
    de_off = flc.DiverseEnsemble(
        task="multiclass",
        num_class=4,
        preset="fast",
        selector="nn_logistic_simplex",
        multiclass_temperature=False,
        nfold=3,
        num_boost_round=40 if is_cpu else 80,
        early_stopping_rounds=15,
        include_oblique=False,
        base_params={"num_threads": 2} if is_cpu else {},
        device_type=device_type,
        seed=42,
    ).fit(X[:380], y[:380])
    assert de_off.multiclass_temperature_ == 1.0
    assert de_off.multiclass_temperature_applied_ is False


@pytest.mark.parametrize("feature_fraction", [1.0, 0.75])
def test_cuda_multiclass_trainer_respects_allowed_features_mask(feature_fraction):
    if os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")
    rng = np.random.default_rng(707)
    n, d_total, nc = 600, 24, 8
    X = rng.normal(size=(n, d_total)).astype(np.float32)
    # Noncontiguous / latter-half allowed mask: disallow even columns & first half so any
    # unmasked secondary-slot lookup immediately splits on the strong masked signal!
    mask = np.zeros(d_total, dtype=np.uint8)
    mask[12:] = 1
    mask[13::2] = 0
    # Put dominant signal in the masked first-half columns [0:nc].
    y = np.argmax(X[:, :nc], axis=1).astype(np.int32)
    ds = flc.Dataset(X, label=y).construct()
    masks = np.vstack([mask, mask, mask])
    res = flc.ensemble.train_fold_members(
        train_set=ds,
        base_params={
            "objective": "multiclass",
            "num_class": nc,
            "device_type": "cuda",
            "max_depth": 4,
            "num_leaves": 15,
            "feature_fraction": feature_fraction,
            "min_data_in_leaf": 5,
            "verbose": -1,
        },
        member_overrides=[{"seed": 1}, {"seed": 2}, {"seed": 3}],
        member_fold_ids=[0, 1, 2],
        member_max_iterations=[15, 15, 15],
        member_early_stopping_rounds=[10, 10, 10],
        member_oof_groups=[0, 0, 0],
        num_oof_groups=1,
        fold_ids=(np.arange(n) % 3).astype(np.uint8),
        num_boost_round=15,
        early_stopping_rounds=10,
        num_classes=nc,
        member_feature_masks=masks,
        return_oof=True,
    )
    imp = sum(b.feature_importance("split") for b in res["boosters"])
    disallowed = np.flatnonzero(mask == 0)
    allowed = np.flatnonzero(mask == 1)
    assert int(imp[allowed].sum()) > 0
    assert int(imp[disallowed].sum()) == 0, f"Masked columns leaked into CUDA multiclass trees: {imp[disallowed]}"

    # Also verify CUDA RF batched forest trainer respects noncontiguous feature masks.
    y_bin = (X[:, 0] > 0.0).astype(np.float32)
    ds_rf = flc.Dataset(X, label=y_bin).construct()
    res_rf = flc.ensemble.train_fold_members(
        train_set=ds_rf,
        base_params={
            "objective": "binary",
            "boosting": "rf",
            "device_type": "cuda",
            "max_depth": 4,
            "num_leaves": 15,
            "feature_fraction": 0.75,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "min_data_in_leaf": 5,
            "verbose": -1,
        },
        member_overrides=[{"seed": 11}, {"seed": 12}],
        member_fold_ids=[0, 1],
        member_max_iterations=[12, 12],
        member_early_stopping_rounds=[0, 0],
        member_oof_groups=[0, 0],
        num_oof_groups=1,
        fold_ids=(np.arange(n) % 2).astype(np.uint8),
        num_boost_round=12,
        early_stopping_rounds=0,
        member_feature_masks=np.vstack([mask, mask]),
        return_oof=True,
    )
    imp_rf = sum(b.feature_importance("split") for b in res_rf["boosters"])
    assert int(imp_rf[allowed].sum()) > 0
    assert int(imp_rf[disallowed].sum()) == 0, f"Masked columns leaked into CUDA RF trees: {imp_rf[disallowed]}"


def test_rff_review_edge_cases_weights_mutation_and_upfront_validation():
    # 1. Zero-weight rows must not perturb column standardization or predictions.
    X1 = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0], [5.0, 6.0]], dtype=np.float32)
    X2 = X1.copy()
    X2[0, :] = 1e9
    y = np.array([100.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    sw = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    fids = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
    m1 = flc.RFFKernelModel(task="regression", n_rff=16, seed=7, lambdas=(0.1,)).fit_cv(X1, y, fids, sample_weight=sw)
    m2 = flc.RFFKernelModel(task="regression", n_rff=16, seed=7, lambdas=(0.1,)).fit_cv(X2, y, fids, sample_weight=sw)
    np.testing.assert_allclose(m1.predict(X1[1:]), m2.predict(X1[1:]), rtol=1e-12, atol=1e-12)

    # 2. Extreme uneven sample weights [1e20, 1, 1] must not cancel tr_w or corrupt OOF!
    Xc = np.ones((3, 2), dtype=np.float32)
    yc = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    fc = np.array([0, 1, 2], dtype=np.int32)
    swc = np.array([1e20, 1.0, 1.0], dtype=np.float64)
    mr = flc.RFFKernelModel(task="regression", n_rff=8, seed=1, lambdas=(0.1,)).fit_cv(Xc, yc, fc, sample_weight=swc)
    np.testing.assert_allclose(mr.oof_, np.ones(3), rtol=1e-6, atol=1e-6)
    mb = flc.RFFKernelModel(task="binary", n_rff=8, seed=1, lambdas=(0.1,)).fit_cv(Xc, yc, fc, sample_weight=swc)
    assert np.all(mb.oof_ > 10.0)

    # 3. Mutating n_rff after fit cannot trigger OOB native reads; bad buffer shapes raise FalcataError.
    p_orig = m1.predict(X1[1:])
    m1.n_rff = 2048
    np.testing.assert_array_equal(m1.predict(X1[1:]), p_orig)
    m1.weights_ = np.zeros(3, dtype=np.float64)
    with pytest.raises(flc.basic.FalcataError, match="inconsistent shapes"):
        m1.predict(X1[1:])

    # 4. Fractional fold_ids rejected cleanly.
    with pytest.raises(ValueError, match="integral"):
        flc.RFFKernelModel(n_rff=8).fit_cv(X1, y, np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5]))

    # 5. Upfront validation on DiverseEnsemble(rff_kernel=True) rejects incompatible objectives & reg_sqrt.
    rng = np.random.default_rng(19)
    Xr = rng.normal(size=(60, 4)).astype(np.float32)
    yr = np.abs(rng.normal(size=60)) + 1.0
    with pytest.raises(ValueError, match="identity-scale L2"):
        flc.DiverseEnsemble(
            task="regression",
            preset="fast",
            nfold=3,
            rff_kernel=True,
            base_params={"objective": "poisson"},
            device_type="cpu",
        ).fit(Xr, yr)
    with pytest.raises(ValueError, match="identity-scale L2"):
        flc.DiverseEnsemble(
            task="regression",
            preset="fast",
            nfold=3,
            rff_kernel=True,
            base_params={"reg_sqrt": True},
            device_type="cpu",
        ).fit(Xr, yr)


def test_rff_kernel_auto_and_dataframe_with_promoted_binary_cat():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(808)
    n = 300
    df = pd.DataFrame(
        {
            "x0": rng.normal(size=n).astype(np.float32),
            "x1": rng.normal(size=n).astype(np.float32),
            "x2": rng.normal(size=n).astype(np.float32),
            "bin_cat": pd.Categorical(rng.choice(["no", "yes"], size=n)),
            "multi_cat": pd.Categorical(rng.choice(["a", "b", "c"], size=n)),
        }
    )
    y = (
        2.0 * np.sin(df["x0"].to_numpy())
        + 0.8 * (df["x1"].to_numpy() ** 2)
        + 0.5 * (df["bin_cat"] == "yes").to_numpy(dtype=np.float64)
        + rng.normal(scale=0.1, size=n)
    )
    de = flc.DiverseEnsemble(
        task="regression",
        preset="standard",
        nfold=3,
        num_boost_round=25,
        early_stopping_rounds=10,
        include_oblique=False,
        include_linear_trees=False,
        skewed_target=False,
        rff_kernel="auto",
        rff_n_features=64,
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=42,
    ).fit(df.iloc[:240], y[:240])
    assert de.rff_applied_ is True
    preds = de.predict(df.iloc[240:])
    assert preds.shape == (60,)
    assert np.all(np.isfinite(preds))
    # Default rff_kernel=False preserves pure-tree single-Booster export.
    de_def = flc.DiverseEnsemble(
        task="regression",
        preset="standard",
        nfold=3,
        num_boost_round=25,
        early_stopping_rounds=10,
        include_oblique=False,
        include_linear_trees=False,
        skewed_target=False,
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=42,
    ).fit(df.iloc[:240], y[:240])
    assert de_def.rff_applied_ is False
    bst = de_def.to_booster()
    np.testing.assert_allclose(bst.predict(df.iloc[240:]), de_def.predict(df.iloc[240:]), rtol=1e-6, atol=1e-6)
