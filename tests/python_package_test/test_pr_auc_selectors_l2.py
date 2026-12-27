# coding: utf-8
"""Tests for native C++ Platt-calibrated PR-AUC/AUC selectors, pr_auc_blend, and imbalanced L2 compression (#902)."""

import os
import pickle

import numpy as np
import pytest

import falcata as flc

cuda_only = pytest.mark.skipif(
    os.getenv("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    y_s = (y_true[order] > 0.5).astype(np.float64)
    total_pos = float(np.sum(y_s))
    if total_pos <= 0.0:
        return 0.0
    tp = np.cumsum(y_s)
    fp = np.cumsum(1.0 - y_s)
    return float(np.sum((tp / np.maximum(tp + fp, 1.0)) * y_s) / total_pos)


def _logloss(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-15, 1.0 - 1e-15)
    y = (y_true > 0.5).astype(np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def test_platt_calibrated_pr_auc_and_blend_selectors():
    """Native C++ Platt calibration preserves exact PR-AUC while strictly calibrating LogLoss."""
    rng = np.random.default_rng(77)
    n = 1200
    f0 = rng.standard_normal(n)
    f1 = rng.standard_normal(n)
    p_true = 1.0 / (1.0 + np.exp(-(2.0 * f0 + 1.5 * f1 - 3.2)))
    y = (rng.uniform(size=n) < p_true).astype(np.float64)
    # Intentionally scaled and shifted candidate logits so Platt calibration has nontrivial work.
    oof = np.column_stack(
        [
            0.25 * (2.0 * f0 + 1.5 * f1) + 0.5,
            3.0 * (f0 + 0.2 * rng.standard_normal(n)) - 0.8,
            -0.5 * f0 + rng.standard_normal(n),
        ]
    )
    fids = (np.arange(n) % 4).astype(np.uint8)

    res_raw = flc.select_ensemble_weights(oof, y, task="binary", method="caruana_pr_auc", fold_ids=fids)
    res_cal = flc.select_ensemble_weights(oof, y, task="binary", method="caruana_pr_auc_calibrated", fold_ids=fids)
    res_auc = flc.select_ensemble_weights(oof, y, task="binary", method="caruana_auc_calibrated", fold_ids=fids)
    res_log = flc.select_ensemble_weights(oof, y, task="binary", method="nn_logistic", fold_ids=fids)
    res_blend = flc.select_ensemble_weights(oof, y, task="binary", method="pr_auc_blend", fold_ids=fids)

    z_raw = oof @ res_raw.weights + res_raw.intercept
    z_cal = oof @ res_cal.weights + res_cal.intercept
    z_log = oof @ res_log.weights + res_log.intercept
    z_blend = oof @ res_blend.weights + res_blend.intercept

    assert abs(_pr_auc(y, z_cal) - _pr_auc(y, z_raw)) < 1e-6
    assert res_cal.oof_metric < res_raw.oof_metric
    assert np.isfinite(res_auc.oof_metric)
    assert _logloss(y, 1.0 / (1.0 + np.exp(-z_blend))) <= _logloss(y, 1.0 / (1.0 + np.exp(-z_log))) * 1.006
    assert _pr_auc(y, z_blend) >= _pr_auc(y, z_log) - 1e-6

    # fit_intercept=False solves 1-D scale without bias, and short fold_ids raises ValueError.
    res_nob = flc.select_ensemble_weights(
        oof, y, task="binary", method="caruana_pr_auc_calibrated", fit_intercept=False
    )
    assert res_nob.intercept == 0.0
    assert np.isfinite(res_nob.oof_metric)
    with pytest.raises(ValueError, match="fold_ids length"):
        flc.select_ensemble_weights(oof, y, task="binary", method="pr_auc_blend", fold_ids=np.zeros(5, dtype=np.uint8))


@cuda_only
def test_diverse_ensemble_pr_auc_blend_and_l2_compress_cuda():
    """pr_auc_blend compiles to one Booster and imbalanced L2 stacking works with compress('auto')."""
    rng = np.random.default_rng(9023)
    n = 1200
    X = rng.standard_normal((n, 8)).astype(np.float32)
    y = (2.0 * X[:, 0] + 1.4 * X[:, 1] - 0.8 * X[:, 2] * X[:, 3] - 2.6 + 0.4 * rng.standard_normal(n) > 0.0).astype(
        np.float32
    )
    X_tr, X_te = X[:900], X[900:]
    y_tr = y[:900]

    ens = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        num_boost_round=60,
        early_stopping_rounds=15,
        selector="pr_auc_blend",
        device_type="cuda",
        seed=42,
    ).fit(X_tr, y_tr)
    p_ens = ens.predict(X_te)
    np.testing.assert_allclose(p_ens, ens.to_booster().predict(X_te), rtol=1e-6, atol=1e-6)

    ens_l2 = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        num_boost_round=60,
        early_stopping_rounds=15,
        selector="mean",
        meta_learner="gbdt_residual",
        device_type="cuda",
        seed=42,
    ).fit(X_tr, y_tr)
    assert ens_l2.l2_applied_ is True
    p_before = ens_l2.predict(X_te)
    ens_l2.compress("auto", X_sample=X_tr[:64])
    p_l2 = ens_l2.predict(X_te)
    assert p_l2.shape == (300,)
    assert np.all(np.isfinite(p_l2))
    np.testing.assert_allclose(p_l2, p_before, rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="L2 residual stacking"):
        ens_l2.predict(X_te, pred_leaf=True)
    rt = pickle.loads(pickle.dumps(ens_l2))
    np.testing.assert_allclose(rt.predict(X_te), p_before, rtol=1e-5, atol=1e-5)
