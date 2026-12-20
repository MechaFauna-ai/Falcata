# coding: utf-8
"""Tests for PR 13: linear_tree extrapolation guard & native C++ regression selector outlier guard."""

import pickle

import numpy as np
import pandas as pd
import pytest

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
    fids = (np.arange(n) % 5).astype(np.uint8)

    # Test wild family in first, middle, and last column positions.
    for wild_pos, cols in ((0, [f2, f0, f1]), (1, [f0, f2, f1]), (2, [f0, f1, f2])):
        oof = np.column_stack(cols)
        for method in ("nn_ridge", "nn_ridge_simplex", "caruana", "best", "top_k"):
            res = select_and_merge_ensemble(oof, y, task="regression", method=method, fold_ids=fids, top_k=2)
            assert res["weights"][wild_pos] == 0.0, (
                f"Extrapolating family at col {wild_pos} should be zero-weighted for {method}, got {res['weights']}"
            )
            assert float(np.sum(res["weights"])) > 0.0
            # Recomputed OOF RMSE must match exact weighted combination of the surviving columns.
            pred_oof = oof @ res["weights"] + res["intercept"]
            expected_rmse = float(np.sqrt(np.mean((pred_oof - y) ** 2)))
            np.testing.assert_allclose(res["oof_metric"], expected_rmse, rtol=1e-9, atol=1e-9)

    # Explicit "mean" must NOT override uniform 1/M averaging.
    oof_last = np.column_stack([f0, f1, f2])
    res_mean = select_and_merge_ensemble(oof_last, y, task="regression", method="mean", fold_ids=fids)
    np.testing.assert_allclose(res_mean["weights"], [1 / 3, 1 / 3, 1 / 3], atol=1e-12)

    # Exactly one safe family remaining.
    oof_one_safe = np.column_stack([f2, f0, f2 * 1.05])
    res_one = select_and_merge_ensemble(oof_one_safe, y, task="regression", method="nn_ridge", fold_ids=fids)
    assert res_one["weights"][0] == 0.0
    assert res_one["weights"][2] == 0.0
    assert res_one["weights"][1] > 0.0

    # If ALL families exceed bounds, selector must fall back gracefully without crashing.
    oof_all_wild = np.column_stack([f2, f2 * 1.1])
    res_all = select_and_merge_ensemble(oof_all_wild, y, task="regression", method="nn_ridge", fold_ids=fids)
    assert np.all(np.isfinite(res_all["weights"]))

    # Constant target -> y_span == 0 -> guard is no-op.
    y_const = np.full(n, 7.0)
    res_const = select_and_merge_ensemble(oof_last, y_const, task="regression", method="nn_ridge", fold_ids=fids)
    assert np.all(np.isfinite(res_const["weights"]))

    # Non-finite OOF inputs must still be rejected cleanly.
    oof_nan = oof_last.copy()
    oof_nan[0, 0] = np.nan
    with pytest.raises(flc.basic.FalcataError, match="must be finite"):
        select_and_merge_ensemble(oof_nan, y, task="regression", method="nn_ridge", fold_ids=fids)


def test_native_regression_selector_zero_weight_rows_and_binary_parity():
    """Zero-weight rows must not disqualify regression families, and binary selectors must be unaffected."""
    # Regression with zero-weight row carrying an extreme OOF value for the exact family 0.
    y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    w = np.array([1.0, 1.0, 0.0], dtype=np.float64)
    oof = np.array([[0.0, 1.0], [1.0, 0.0], [500.0, 0.0]], dtype=np.float64)
    res = select_and_merge_ensemble(oof, y, task="regression", method="best", sample_weight=w)
    np.testing.assert_allclose(res["weights"], [1.0, 0.0], atol=1e-12)
    assert res["oof_metric"] == pytest.approx(0.0, abs=1e-12)

    # Member booster merging when first family is rejected and surviving families have multiple fold boosters.
    rng = np.random.default_rng(71)
    X = rng.normal(size=(160, 4)).astype(np.float32)
    y_reg = (2.0 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(scale=0.2, size=160)).astype(np.float64)
    dset = flc.Dataset(X, label=y_reg, free_raw_data=False).construct()
    b0a = flc.train({"objective": "regression", "num_leaves": 7, "num_threads": 2, "seed": 1}, dset, 5)
    b0b = flc.train({"objective": "regression", "num_leaves": 7, "num_threads": 2, "seed": 2}, dset, 5)
    b1a = flc.train({"objective": "regression", "num_leaves": 15, "num_threads": 2, "seed": 3}, dset, 8)
    b1b = flc.train({"objective": "regression", "num_leaves": 15, "num_threads": 2, "seed": 4}, dset, 8)
    p0 = 0.5 * (b0a.predict(X) + b0b.predict(X))
    p1 = 0.5 * (b1a.predict(X) + b1b.predict(X))
    p0_wild = p0.copy()
    p0_wild[0] = -1e6
    fids = (np.arange(160) % 4).astype(np.uint8)
    res_m = select_and_merge_ensemble(
        np.column_stack([p0_wild, p1]),
        y_reg,
        task="regression",
        method="nn_ridge",
        fold_ids=fids,
        member_boosters=[b0a, b0b, b1a, b1b],
        member_family_ids=[0, 0, 1, 1],
    )
    assert res_m["weights"][0] == 0.0
    assert res_m["weights"][1] > 0.0
    assert res_m["merged_booster"] is not None
    np.testing.assert_allclose(
        res_m["merged_booster"].predict(X),
        res_m["weights"][1] * p1 + res_m["intercept"],
        rtol=1e-5,
        atol=1e-5,
    )

    # Binary selectors with large +/-30 logits must NOT be filtered by the regression guard.
    n = 200
    y_bin = (rng.uniform(size=n) > 0.5).astype(np.float64)
    oof_bin = np.column_stack([np.where(y_bin > 0, 30.0, -30.0), np.where(y_bin > 0, 1.0, -1.0)])
    fids_b = (np.arange(n) % 5).astype(np.uint8)
    for m in ("nn_logistic", "pr_auc_blend", "auc_blend"):
        rb = select_and_merge_ensemble(oof_bin, y_bin, task="binary", method=m, fold_ids=fids_b)
        assert rb["weights"][0] > 0.0


def test_linear_only_and_mixed_regression_clip_envelope_exact():
    """Both linear-only and mixed linear regression selections must enforce exact half-span clipping + compress/pickle."""
    rng = np.random.default_rng(101)
    n = 260
    X = rng.normal(size=(n, 4)).astype(np.float32)
    y = (3.0 * X[:, 0] - 2.0 * X[:, 1] + 0.5 * X[:, 2] + rng.normal(scale=0.1, size=n)).astype(np.float32)
    X_tr, y_tr = X[:220], y[:220]
    X_extreme = np.zeros((4, 4), dtype=np.float32)
    X_extreme[0, 0] = 500.0
    X_extreme[1, 0] = -500.0
    X_extreme[2, 1] = -500.0
    X_extreme[3, 1] = 500.0

    lin_spec = flc.ModelSpec(
        name="lin_only",
        params={
            "boosting": "gbdt",
            "linear_tree": True,
            "max_depth": 3,
            "num_leaves": 7,
            "learning_rate": 0.1,
            "linear_lambda": 1.0,
            "min_data_in_leaf": 25,
        },
    )
    const_spec = flc.ModelSpec(
        name="const_weak",
        params={
            "boosting": "gbdt",
            "max_depth": 1,
            "num_leaves": 2,
            "learning_rate": 0.01,
            "min_data_in_leaf": 40,
        },
    )

    y_lo, y_hi = float(np.min(y_tr)), float(np.max(y_tr))
    y_span = y_hi - y_lo

    # Case 1: Exclusively linear catalog ([1.0]).
    ens_only = flc.DiverseEnsemble(
        task="regression",
        specs=[lin_spec],
        nfold=3,
        selector="best",
        include_oblique=False,
        include_linear_trees=False,
        feature_interactions=False,
        groupby_aggs=False,
        num_boost_round=40,
        early_stopping_rounds=10,
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=11,
    ).fit(X_tr, y_tr)
    assert ens_only.linear_booster_ is not None
    assert ens_only.unified_booster_ is None
    assert ens_only._linear_clip_bounds_ is not None
    raw_unclipped = np.asarray(ens_only.linear_booster_.predict(X_extreme, raw_score=True), dtype=np.float64)
    # Prove the unclipped linear prediction actually blows past the envelope!
    assert float(np.max(raw_unclipped)) > y_hi + 2.0 * y_span
    assert float(np.min(raw_unclipped)) < y_lo - 2.0 * y_span

    lo_b, hi_b = ens_only._linear_clip_bounds_
    p_only = ens_only.predict(X_extreme)
    np.testing.assert_allclose(p_only, np.clip(raw_unclipped, lo_b, hi_b), rtol=1e-12, atol=1e-12)
    assert float(np.min(p_only)) >= lo_b - 1e-9
    assert float(np.max(p_only)) <= hi_b + 1e-9

    # pred_leaf / pred_contrib must raise cleanly rather than silently clipping leaf indices.
    with pytest.raises(ValueError, match="pred_leaf"):
        ens_only.predict(X_extreme, pred_leaf=True)

    # compress("lossless-encoding") and pickle must work and match exact clipped predictions!
    ens_only.compress("lossless-encoding")
    np.testing.assert_allclose(ens_only.predict(X_extreme), p_only, rtol=1e-6, atol=1e-6)
    rt_only = pickle.loads(pickle.dumps(ens_only))
    np.testing.assert_allclose(rt_only.predict(X_extreme), p_only, rtol=1e-6, atol=1e-6)

    # Case 2: Mixed catalog where select("best") picks ONLY linear ([1.0, 0.0]), then select("mean") picks both!
    ens_mix = flc.DiverseEnsemble(
        task="regression",
        specs=[lin_spec, const_spec],
        nfold=3,
        selector="best",
        include_oblique=False,
        include_linear_trees=False,
        feature_interactions=False,
        groupby_aggs=False,
        num_boost_round=40,
        early_stopping_rounds=10,
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=11,
    ).fit(X_tr, y_tr)
    assert ens_mix.selection_.weights[0] == pytest.approx(1.0)
    assert ens_mix.selection_.weights[1] == pytest.approx(0.0)
    assert ens_mix.linear_booster_ is not None
    assert ens_mix.unified_booster_ is None
    p_best = ens_mix.predict(X_extreme)
    assert float(np.max(p_best)) <= ens_mix._linear_clip_bounds_[1] + 1e-9
    ens_mix.compress("lossless-encoding")
    np.testing.assert_allclose(ens_mix.predict(X_extreme), p_best, rtol=1e-6, atol=1e-6)

    # Re-select with "mean" (mixed weights [0.5, 0.5]) after compression and verify exact clip math.
    ens_mix.select(method="mean")
    assert ens_mix.unified_booster_ is not None
    assert ens_mix.linear_booster_ is not None
    expected_mix = np.asarray(ens_mix.unified_booster_.predict(X_extreme, raw_score=True), dtype=np.float64) + np.clip(
        np.asarray(ens_mix.linear_booster_.predict(X_extreme, raw_score=True), dtype=np.float64),
        ens_mix._linear_clip_bounds_[0],
        ens_mix._linear_clip_bounds_[1],
    )
    np.testing.assert_allclose(ens_mix.predict(X_extreme), expected_mix, rtol=1e-12, atol=1e-12)


def test_linear_tree_excludes_feature_pool_interactions_across_combined_pools():
    """With CatCTRPool + FeaturePool + ObliquePool + missing_summary, linear_tree masks out only interactions + oblique."""
    rng = np.random.default_rng(19)
    n = 420
    c0 = rng.integers(0, 14, size=n)
    x0 = rng.uniform(1.0, 5.0, size=n).astype(np.float32)
    x1 = rng.uniform(0.5, 5.0, size=n).astype(np.float32)
    x2 = rng.normal(size=n).astype(np.float32)
    df = pd.DataFrame(
        {
            "c0": pd.Categorical([f"k{v}" for v in c0], categories=[f"k{i}" for i in range(14)]),
            "x0": x0,
            "x1": x1,
            "x2": x2,
        }
    )
    df.loc[[0, 7, 14, 21, 28, 35], "x2"] = np.nan
    y = (10.0 + 3.0 * x0 + 2.0 * x0 * x1 - 1.5 * np.nan_to_num(x2) + 2.5 * (c0 % 3)).astype(np.float32)

    ens = flc.DiverseEnsemble(
        task="regression",
        preset="standard",
        nfold=3,
        selector="nn_ridge",
        cat_ctr=True,
        feature_interactions=True,
        groupby_aggs=True,
        include_oblique=True,
        oblique_projections=8,
        include_linear_trees=True,
        missing_summary=True,
        num_boost_round=40,
        early_stopping_rounds=10,
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=7,
    ).fit(df.iloc[:360], y[:360])

    assert ens.cat_ctr_applied_
    assert ens.feature_pool_applied_
    assert ens.feature_pool_ is not None
    assert ens.oblique_pool_ is not None
    n_inter = ens.feature_pool_.num_interactions_
    assert n_inter >= 1
    ctr_end = int(ens._n_after_ctr_features)
    fp_end = int(ens._n_after_fp_features)
    ob_n = int(ens.oblique_pool_.num_projections)

    lin_idx = [i for i, sp in enumerate(ens.specs_) if sp.params.get("linear_tree")]
    assert len(lin_idx) >= 1
    for i in lin_idx:
        for bst in ens.family_boosters_[i]:
            imp = bst.feature_importance(importance_type="split")
            assert imp[ctr_end : ctr_end + n_inter].sum() == 0
            assert imp[fp_end : fp_end + ob_n].sum() == 0

    X_te = df.iloc[360:].copy()
    X_te.iloc[0, 2] = 0.0
    X_te.iloc[1, 1] = 500.0
    preds = ens.predict(X_te)
    assert np.all(np.isfinite(preds))
    rt = pickle.loads(pickle.dumps(ens))
    np.testing.assert_allclose(rt.predict(X_te), preds, rtol=1e-5, atol=1e-5)


def test_linear_tree_catalog_defaults():
    """Built-in linear_tree families must use hardened regularization defaults (d4: 35/10/5, d6: 50/20/10)."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 4)).astype(np.float32)
    y = (2.0 * X[:, 0] - X[:, 1] + rng.normal(scale=0.2, size=300)).astype(np.float32)
    ens = flc.DiverseEnsemble(
        task="regression",
        preset="automl",
        nfold=3,
        include_oblique=False,
        include_linear_trees=True,
        num_boost_round=8,
        early_stopping_rounds=0,
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=1,
    ).fit(X, y)
    by_name = {sp.name: sp for sp in ens.specs_ if sp.params.get("linear_tree")}
    assert "gbdt_linear_d4" in by_name
    assert "gbdt_linear_d6" in by_name
    assert int(by_name["gbdt_linear_d4"].params["min_data_in_leaf"]) == 35
    assert float(by_name["gbdt_linear_d4"].params["linear_lambda"]) == pytest.approx(10.0)
    assert float(by_name["gbdt_linear_d4"].params["lambda_l2"]) == pytest.approx(5.0)
    assert int(by_name["gbdt_linear_d6"].params["min_data_in_leaf"]) == 50
    assert float(by_name["gbdt_linear_d6"].params["linear_lambda"]) == pytest.approx(20.0)
    assert float(by_name["gbdt_linear_d6"].params["lambda_l2"]) == pytest.approx(10.0)
