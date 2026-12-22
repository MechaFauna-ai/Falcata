# coding: utf-8
"""Tests for calibrated-first pr_auc_blend v2 (SelectBinaryRankBlendCV) and rare-minority wide FeaturePool guard."""

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, log_loss

import falcata as flc
from falcata.diverse_ensemble import select_ensemble_weights
from falcata.ensemble import _stable_sigmoid


def test_pr_auc_blend_calibrated_first_strictly_improves_ap_and_bounds_ll():
    """Rare-positive scenario where a rank-superior family strictly improves PR-AUC within the scale-aware LL cap."""
    rng = np.random.default_rng(17)
    n = 10000
    fids = (np.arange(n) % 5).astype(np.uint8)
    z_sig = rng.normal(size=n)
    p_true = _stable_sigmoid(-4.8 + 2.0 * z_sig)
    y = (rng.uniform(size=n) < p_true).astype(np.float64)

    # Family 0: accurate bulk logloss calibration, but saturated on the top tail (hurts PR-AUC).
    z0 = np.minimum(-4.8 + 2.0 * z_sig + rng.normal(0.0, 0.25, size=n), -1.0)
    # Family 1: clean top-tail ranker (much higher AP) with noisier deep negatives.
    z1 = np.where(z_sig > 1.0, -4.8 + 2.0 * z_sig + rng.normal(0.0, 0.15, size=n), -4.5 + rng.normal(0.0, 1.3, size=n))
    # Family 2: weak correlated model.
    z2 = -4.8 + 1.0 * z_sig + rng.normal(0.0, 1.0, size=n)
    oof = np.column_stack([z0, z1, z2])

    res_log = select_ensemble_weights(oof, y, task="binary", method="nn_logistic", fold_ids=fids)
    res_blend = select_ensemble_weights(oof, y, task="binary", method="pr_auc_blend", fold_ids=fids)

    z_log = oof @ res_log.weights + res_log.intercept
    z_blend = oof @ res_blend.weights + res_blend.intercept
    ap_log = float(average_precision_score(y, z_log))
    ap_blend = float(average_precision_score(y, z_blend))
    ll_log = float(log_loss(y, _stable_sigmoid(z_log)))
    ll_blend = float(log_loss(y, _stable_sigmoid(z_blend)))

    # Must strictly improve PR-AUC over nn_logistic while respecting the scale-aware LogLoss cap.
    assert ap_blend > ap_log + 2e-3
    assert ll_blend <= min(ll_log * 1.005 + 1.5e-4, ll_log * 1.05) + 1e-6


def test_pr_auc_blend_weight_scale_invariance_and_runner_up_survival():
    """Multiplying sample_weight by any positive constant must not change pr_auc_blend selection."""
    rng = np.random.default_rng(77)
    n = 1500
    fids = (np.arange(n) % 5).astype(np.uint8)
    z_true = -3.2 + 1.4 * rng.normal(size=n)
    y = (rng.uniform(size=n) < _stable_sigmoid(z_true)).astype(np.float64)
    cols = [z_true + rng.normal(0.0, 0.5 + 0.1 * j, size=n) for j in range(6)]
    cols += [rng.normal(-3.0, 1.0, size=n) for _ in range(4)]
    oof = np.column_stack(cols)
    sw = rng.uniform(0.5, 2.0, size=n)
    sw[fids == 4] = 0.0  # zero-weight fold

    res_1 = select_ensemble_weights(oof, y, task="binary", method="pr_auc_blend", fold_ids=fids, sample_weight=sw)
    res_lo = select_ensemble_weights(
        oof, y, task="binary", method="pr_auc_blend", fold_ids=fids, sample_weight=sw / 1024.0
    )
    res_hi = select_ensemble_weights(
        oof, y, task="binary", method="pr_auc_blend", fold_ids=fids, sample_weight=sw * 1024.0
    )
    res_log = select_ensemble_weights(oof, y, task="binary", method="nn_logistic", fold_ids=fids, sample_weight=sw)

    # Weight-scale invariance across 6 orders of magnitude.
    np.testing.assert_allclose(res_1.weights, res_lo.weights, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res_1.weights, res_hi.weights, rtol=1e-5, atol=1e-5)
    assert res_1.intercept == pytest.approx(res_lo.intercept, abs=1e-5)
    assert res_1.intercept == pytest.approx(res_hi.intercept, abs=1e-5)

    # Runner-up survival: pr_auc_blend must never regress below nn_logistic weighted AP.
    ap_1 = float(average_precision_score(y, oof @ res_1.weights + res_1.intercept, sample_weight=sw))
    ap_log = float(average_precision_score(y, oof @ res_log.weights + res_log.intercept, sample_weight=sw))
    assert ap_1 >= ap_log - 1e-7


@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("use_folds", [True, False])
def test_pr_auc_blend_v2_nested_and_fallback_contract(fit_intercept, use_folds):
    rng = np.random.default_rng(77)
    n = 1500
    fids = (np.arange(n) % 5).astype(np.uint8) if use_folds else None
    z_true = -3.2 + 1.4 * rng.normal(size=n)
    y = (rng.uniform(size=n) < _stable_sigmoid(z_true)).astype(np.float64)
    cols = [z_true + rng.normal(0.0, 0.5 + 0.1 * j, size=n) for j in range(6)]
    cols += [rng.normal(-3.0, 1.0, size=n) for _ in range(4)]
    oof = np.column_stack(cols)
    sw = rng.uniform(0.5, 2.0, size=n)
    if use_folds:
        sw[fids == 4] = 0.0

    res = select_ensemble_weights(
        oof,
        y,
        task="binary",
        method="pr_auc_blend",
        fold_ids=fids,
        sample_weight=sw,
        fit_intercept=fit_intercept,
    )
    assert res.weights.shape == (10,)
    assert np.all(np.isfinite(res.weights))
    assert np.all(res.weights >= 0.0)
    assert np.isfinite(res.intercept)
    if not fit_intercept:
        assert res.intercept == 0.0


def test_rare_minority_noisy_wide_feature_pool_guard_and_override():
    """Auto interactions/groupby are skipped on rare-minority high-missingness wide tables, while True overrides."""
    rng = np.random.default_rng(99)
    n, d = 600, 104
    X = rng.normal(size=(n, d)).astype(np.float32)
    # Create strong multiplicative interaction in columns 0 and 1 so FeaturePool definitely keeps pairs when enabled.
    prod = X[:, 0] * X[:, 1]
    y = (prod > np.quantile(prod, 0.96)).astype(np.float32)  # 4% positive (< 5%)
    # Inject 45% NaNs in columns 2..d-1 so overall na_rate >= 0.30 while columns 0..1 stay clean.
    miss = rng.uniform(size=(n, d - 2)) < 0.45
    X[:, 2:][miss] = np.nan

    # Auto mode (even with imbalance=False!): skips noisy FeaturePool interactions/groupby.
    de_auto = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        num_boost_round=8,
        early_stopping_rounds=0,
        include_oblique=False,
        imbalance=False,
        device_type="cpu",
        seed=7,
    ).fit(X, y)
    assert de_auto.minority_rate_ is not None
    assert de_auto.minority_rate_ < 0.05
    assert de_auto.na_rate_ >= 0.30
    assert de_auto.feature_pool_ is None

    # Explicit feature_interactions=True bypasses the guard and builds the FeaturePool!
    de_force = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        num_boost_round=8,
        early_stopping_rounds=0,
        include_oblique=False,
        imbalance=False,
        feature_interactions=True,
        device_type="cpu",
        seed=7,
    ).fit(X, y)
    assert de_force.feature_pool_ is not None
    probs = de_force.predict(X[:20])
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
