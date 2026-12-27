# coding: utf-8
"""Tests for PR 21: nested-CV fold-bagged binary ranking selectors (roc_auc_optimal/auc_blend/pr_auc_blend)
and categorical regularization diversity families."""

import os

import numpy as np
import pytest
from sklearn.metrics import log_loss, roc_auc_score

import falcata as flc


def test_nested_cv_rank_blend_selectors_and_edge_cases():
    rng = np.random.default_rng(2101)
    n = 600
    fids = (np.arange(n) % 5).astype(np.uint8)
    z_true = rng.normal(scale=1.5, size=n)
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-z_true))).astype(np.float64)

    # Family 0: well-calibrated moderate signal.
    # Family 1: strongly shifted & scaled ranking champion (terrible raw logloss, superior ROC-AUC).
    # Family 2: pure noise.
    # Family 3: complementary signal.
    f0 = 0.7 * z_true + rng.normal(scale=1.0, size=n)
    f1 = 5.0 * (z_true + rng.normal(scale=0.35, size=n)) + 4.0
    f2 = rng.normal(scale=2.0, size=n)
    f3 = 0.9 * z_true + rng.normal(scale=0.6, size=n)
    X_oof = np.column_stack([f0, f1, f2, f3])

    res_log = flc.select_ensemble_weights(X_oof, y, task="binary", method="nn_logistic", fold_ids=fids)
    res_auc_blend = flc.select_ensemble_weights(X_oof, y, task="binary", method="auc_blend", fold_ids=fids)
    res_roc_opt = flc.select_ensemble_weights(X_oof, y, task="binary", method="roc_auc_optimal", fold_ids=fids)
    res_pr_blend = flc.select_ensemble_weights(X_oof, y, task="binary", method="pr_auc_blend", fold_ids=fids)

    for res in (res_log, res_auc_blend, res_roc_opt, res_pr_blend):
        assert res.weights.shape == (4,)
        assert np.all(np.isfinite(res.weights))
        assert np.all(res.weights >= 0.0)
        assert np.isfinite(res.intercept)
        assert res.prediction_space == "raw"

    # roc_auc_optimal must achieve at least as high ROC-AUC as nn_logistic on the shifted champion.
    auc_log = roc_auc_score(y, X_oof @ res_log.weights + res_log.intercept)
    auc_opt = roc_auc_score(y, X_oof @ res_roc_opt.weights + res_roc_opt.intercept)
    assert auc_opt >= auc_log - 1e-4

    # Fallback path (fold_ids=None) and nested-CV with sample_weight + fit_intercept=False + non-contiguous folds.
    sw = rng.uniform(0.5, 2.0, size=n)
    res_nofold = flc.select_ensemble_weights(
        X_oof, y, task="binary", method="roc_auc_optimal", fold_ids=None, sample_weight=sw, fit_intercept=False
    )
    assert res_nofold.intercept == 0.0
    assert np.all(res_nofold.weights >= 0.0)

    noncontig_fids = np.array([3, 7, 9], dtype=np.uint8)[np.arange(n) % 3]
    res_weighted_cv = flc.select_ensemble_weights(
        X_oof,
        y,
        task="binary",
        method="roc_auc_optimal",
        fold_ids=noncontig_fids,
        sample_weight=sw,
        fit_intercept=False,
    )
    assert res_weighted_cv.intercept == 0.0
    assert np.all(np.isfinite(res_weighted_cv.weights))
    assert np.all(res_weighted_cv.weights >= 0.0)

    # Degenerate fold_ids (single fold & single-class complement) fall back cleanly without error.
    res_onefold = flc.select_ensemble_weights(
        X_oof, y, task="binary", method="auc_blend", fold_ids=np.zeros(n, dtype=np.uint8)
    )
    assert np.all(np.isfinite(res_onefold.weights))
    fids_single_cls_comp = (y > 0.5).astype(np.uint8)  # fold 0 has all negatives, fold 1 has all positives
    res_scc = flc.select_ensemble_weights(
        X_oof, y, task="binary", method="roc_auc_optimal", fold_ids=fids_single_cls_comp
    )
    assert np.all(np.isfinite(res_scc.weights))

    # Zero-weight validation fold must not perturb bagged weights!
    X_small = X_oof[:90]
    y_small = y[:90]
    f_small = (np.arange(90) % 3).astype(np.uint8)
    sw_small = np.ones(90, dtype=np.float64)
    res_base = flc.select_ensemble_weights(
        X_small,
        y_small,
        task="binary",
        method="roc_auc_optimal",
        fold_ids=f_small,
        sample_weight=sw_small,
        alphas=[0.01],
    )
    res_zfold = flc.select_ensemble_weights(
        np.vstack([X_small, X_small[:1]]),
        np.concatenate([y_small, [1.0]]),
        task="binary",
        method="roc_auc_optimal",
        fold_ids=np.concatenate([f_small, np.array([9], dtype=np.uint8)]),
        sample_weight=np.concatenate([sw_small, [0.0]]),
        alphas=[0.01],
    )
    np.testing.assert_allclose(res_zfold.weights, res_base.weights, rtol=1e-9, atol=1e-9)

    # Compressed shifted margins: Platt calibration must NOT break logloss via post-hoc scale clipping!
    rng_c = np.random.default_rng(1)
    yc = rng_c.integers(2, size=90).astype(np.float64)
    Xc = 0.1 + 0.01 * (yc[:, None] + rng_c.normal(size=(90, 2)) * 0.35)
    fc = (np.arange(90) % 3).astype(np.uint8)
    res_comp = flc.select_ensemble_weights(Xc, yc, task="binary", method="roc_auc_optimal", fold_ids=fc)
    z_comp = Xc @ res_comp.weights + res_comp.intercept
    p_comp = 1.0 / (1.0 + np.exp(-np.clip(z_comp, -50.0, 50.0)))
    assert log_loss(yc, p_comp) < 0.25

    # Extreme finite margins (+-1e308) and extreme weights ([1e16, 1e16, 2, 2]) must not hang, abort, or produce NaN!
    X_ext = np.array(
        [[1e308, -1e308], [-1e308, 1e308], [0.01, 0.0], [0.0, 0.01], [0.0, 0.0], [0.0, 0.0]],
        dtype=np.float64,
    )
    y_ext = np.array([0.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    f_ext = np.array([0, 0, 1, 1, 1, 1], dtype=np.uint8)
    for m_ext in ("roc_auc_optimal", "pr_auc_blend", "auc_blend"):
        r_ext = flc.select_ensemble_weights(
            X_ext, y_ext, task="binary", method=m_ext, fold_ids=f_ext, alphas=[0.1], caruana_steps=3
        )
        assert np.all(np.isfinite(r_ext.weights))
        assert np.isfinite(r_ext.intercept)

    X_w = np.array([[1.0, 0.5], [-1.0, -0.5], [0.8, 0.2], [-0.8, -0.2]], dtype=np.float64)
    y_w = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    f_w = np.array([0, 0, 1, 1], dtype=np.uint8)
    sw_w = np.array([1e16, 1e16, 2.0, 2.0], dtype=np.float64)
    r_w = flc.select_ensemble_weights(
        X_w, y_w, task="binary", method="roc_auc_optimal", fold_ids=f_w, sample_weight=sw_w
    )
    assert np.all(np.isfinite(r_w.weights))
    assert np.isfinite(r_w.intercept)

    # Regression rejects roc_auc_optimal cleanly.
    with pytest.raises(ValueError, match="binary"):
        flc.select_ensemble_weights(X_oof, y, task="regression", method="roc_auc_optimal")


def test_categorical_regularization_diversity_catalogs():
    for task in ("binary", "regression", "multiclass"):
        sp_no_cat_list = [s.name for s in flc.default_diverse_specs(task=task, preset="max", has_categoricals=False)]
        sp_std_list = [s.name for s in flc.default_diverse_specs(task=task, preset="standard", has_categoricals=True)]
        sp_max_list = [s.name for s in flc.default_diverse_specs(task=task, preset="max", has_categoricals=True)]
        assert len(sp_no_cat_list) == len(set(sp_no_cat_list))
        assert len(sp_std_list) == len(set(sp_std_list))
        assert len(sp_max_list) == len(set(sp_max_list))
        assert "gbdt_cat_smooth_hi" not in sp_no_cat_list
        assert "gbdt_cat_smooth_hi" in sp_std_list
        assert "oblivious_cat_smooth" in sp_max_list
        if task in ("binary", "regression"):
            sp_auto_list = [
                s.name for s in flc.default_diverse_specs(task=task, preset="automl", has_categoricals=True)
            ]
            assert len(sp_auto_list) == len(set(sp_auto_list))
            assert "gbdt_cat_onehot_fine" in sp_auto_list


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_diverse_ensemble_roc_auc_optimal_and_cat_diversity_e2e(device_type):
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(2102)
    n_tr, n_te = 320, 100
    n = n_tr + n_te
    x0 = rng.normal(size=n).astype(np.float32)
    x1 = rng.normal(size=n).astype(np.float32)
    cat_a = pd.Categorical(rng.choice([f"c{i}" for i in range(18)], size=n))
    cat_b = pd.Categorical(rng.choice([f"b{i}" for i in range(8)], size=n))
    df = pd.DataFrame({"x0": x0, "x1": x1, "cat_a": cat_a, "cat_b": cat_b})
    logits = 1.6 * x0 - 1.1 * x1 + 1.4 * (cat_a.codes < 6).astype(float) - 0.8 * (cat_b.codes < 3).astype(float)
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-logits))).astype(np.int32)

    is_cpu = device_type == "cpu"
    de = flc.DiverseEnsemble(
        task="binary",
        preset="standard",
        selector="roc_auc_optimal",
        nfold=3,
        num_boost_round=30 if is_cpu else 60,
        early_stopping_rounds=10,
        include_oblique=False,
        include_linear_trees=False,
        base_params={"num_threads": 2} if is_cpu else {},
        device_type=device_type,
        seed=42,
    ).fit(df.iloc[:n_tr], y[:n_tr])

    spec_names = {sp.name for sp in de.specs_}
    assert "gbdt_cat_smooth_hi" in spec_names

    probs = de.predict(df.iloc[n_tr:])
    assert probs.shape == (n_te,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert roc_auc_score(y[n_tr:], probs) > 0.78

    # Compiles cleanly into a single native Booster with exact prediction parity!
    bst = de.to_booster()
    np.testing.assert_allclose(bst.predict(df.iloc[n_tr:]), probs, rtol=1e-5, atol=1e-5)
