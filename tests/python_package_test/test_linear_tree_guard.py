# coding: utf-8
"""Tests for PR 13: linear_tree extrapolation guard & native C++ regression selector outlier guard."""

import pickle

import numpy as np

import falcata as flc
from falcata.ensemble import select_and_merge_ensemble


def test_native_regression_selector_excludes_extrapolating_family():
    """FLC_EnsembleSelectAndMerge must zero-weight families whose OOF predictions explode beyond 1.5x target span."""
    rng = np.random.default_rng(42)
    n = 300
    y = rng.uniform(10.0, 90.0, size=n)  # span = 80 -> safe range [-110, 210]
    f0 = y + rng.normal(scale=1.5, size=n)
    f1 = y + rng.normal(scale=1.8, size=n)
    # Family 2 looks super accurate almost everywhere EXCEPT 1 catastrophic extrapolation spike (-500)!
    f2 = y + rng.normal(scale=0.3, size=n)
    f2[17] = -500.0
    oof = np.column_stack([f0, f1, f2])
    fids = (np.arange(n) % 5).astype(np.uint8)

    for method in ("nn_ridge", "nn_ridge_simplex", "caruana", "best", "top_k"):
        res = select_and_merge_ensemble(oof, y, task="regression", method=method, fold_ids=fids, top_k=2)
        assert res["weights"][2] == 0.0, (
            f"Extrapolating family should be zero-weighted for {method}, got {res['weights']}"
        )
        assert res["weights"][0] + res["weights"][1] > 0.0

    # Explicit "mean" must NOT override uniform 1/M averaging.
    res_mean = select_and_merge_ensemble(oof, y, task="regression", method="mean", fold_ids=fids)
    np.testing.assert_allclose(res_mean["weights"], [1 / 3, 1 / 3, 1 / 3], atol=1e-12)

    # If ALL families exceed bounds, selector must still fall back gracefully without crashing.
    oof_all_wild = np.column_stack([f2, f2 * 1.1])
    res_all = select_and_merge_ensemble(oof_all_wild, y, task="regression", method="nn_ridge", fold_ids=fids)
    assert np.all(np.isfinite(res_all["weights"]))


def test_linear_tree_excludes_feature_pool_interactions_and_clamps_regression_extrapolation():
    """Linear-tree specs must never split on FeaturePool ratio/product interactions and must stay bounded on test outliers."""
    rng = np.random.default_rng(19)
    n = 450
    x0 = rng.uniform(1.0, 5.0, size=n).astype(np.float32)
    # x1 is positive in training except rare near-zeros; test contains exact 0.0 where x0 / (|x1| + 1e-3) spikes 1000x!
    x1 = rng.uniform(0.5, 5.0, size=n).astype(np.float32)
    x2 = rng.normal(size=n).astype(np.float32)
    X = np.column_stack([x0, x1, x2])
    y = (10.0 + 3.0 * x0 + 2.0 * x0 * x1 - 1.5 * x2 + rng.normal(scale=0.3, size=n)).astype(np.float32)

    X_tr, y_tr = X[:380], y[:380]
    X_te = X[380:].copy()
    # Inject extreme boundary & zero-denominator test rows.
    X_te[0, 1] = 0.0
    X_te[1, 0] = 500.0  # far outside training domain [1, 5]

    ens = flc.DiverseEnsemble(
        task="regression",
        preset="standard",
        nfold=3,
        selector="nn_ridge",
        feature_interactions=True,
        groupby_aggs=False,
        include_oblique=False,
        include_linear_trees=True,
        num_boost_round=60,
        early_stopping_rounds=15,
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=7,
    ).fit(X_tr, y_tr)

    assert ens.feature_pool_applied_ is True
    assert ens.feature_pool_ is not None
    n_inter = ens.feature_pool_.num_interactions_
    assert n_inter >= 1

    # Verify linear-tree boosters NEVER split on FeaturePool interaction columns [3 .. 3 + n_inter).
    lin_idx = [i for i, sp in enumerate(ens.specs_) if sp.params.get("linear_tree")]
    assert len(lin_idx) >= 1
    for i in lin_idx:
        for bst in ens.family_boosters_[i]:
            imp = bst.feature_importance(importance_type="split")
            assert imp[3 : 3 + n_inter].sum() == 0

    # Verify predictions remain finite and bounded even on extreme out-of-domain test inputs.
    preds = ens.predict(X_te)
    assert np.all(np.isfinite(preds))
    y_lo, y_hi = float(np.min(y_tr)), float(np.max(y_tr))
    y_span = y_hi - y_lo
    assert float(np.min(preds)) >= y_lo - 1.0 * y_span
    assert float(np.max(preds)) <= y_hi + 1.0 * y_span

    # Verify compression & pickle preserve the exact same clamped predictions.
    ens.compress("lossless-encoding")
    np.testing.assert_allclose(ens.predict(X_te), preds, rtol=1e-5, atol=1e-4)
    ens_rt = pickle.loads(pickle.dumps(ens))
    np.testing.assert_allclose(ens_rt.predict(X_te), preds, rtol=1e-5, atol=1e-4)


def test_linear_tree_catalog_small_n_floor_and_lambda():
    """Small-N scaling must never shrink linear_tree min_data_in_leaf below 25."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 4)).astype(np.float32)
    y = (2.0 * X[:, 0] - X[:, 1] + rng.normal(scale=0.2, size=300)).astype(np.float32)
    ens = flc.DiverseEnsemble(
        task="regression",
        preset="standard",
        nfold=3,
        include_oblique=False,
        include_linear_trees=True,
        num_boost_round=10,
        early_stopping_rounds=0,
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=1,
    ).fit(X, y)
    lin_specs = [sp for sp in ens.specs_ if sp.params.get("linear_tree")]
    assert len(lin_specs) >= 1
    for sp in lin_specs:
        assert int(sp.params["min_data_in_leaf"]) >= 25
        assert float(sp.params["linear_lambda"]) >= 10.0
