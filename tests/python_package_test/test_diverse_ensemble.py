# coding: utf-8
"""Tests for RF/ERT in CUDAEnsembleTrainer, heterogeneous pruning/intercept merge, C++ selectors, and DiverseEnsemble."""

import os

import numpy as np
import pytest

import falcata as flc

cuda_only = pytest.mark.skipif(
    os.getenv("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _make_synthetic(n: int = 800, f: int = 12, *, task: str = "binary", seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, f)).astype(np.float32)
    signal = 1.5 * X[:, 0] - 1.2 * X[:, 1] + 0.8 * (X[:, 2] * X[:, 3]) + 0.6 * np.sin(X[:, 4] * 2.0)
    if task == "regression":
        y = (signal + 0.3 * rng.standard_normal(n)).astype(np.float32)
    else:
        y = (signal + 0.4 * rng.standard_normal(n) > 0.0).astype(np.float32)
    return X, y


def test_merge_boosters_prunes_zero_weights_and_folds_intercept():
    """Zero-weight members contribute zero trees and intercept folds cleanly into the single merged Booster."""
    X, y = _make_synthetic(n=300, f=8, task="regression", seed=17)
    ds = flc.Dataset(X, label=y, params={"device_type": "cpu"}).construct()
    b0 = flc.train(
        {"objective": "regression", "num_leaves": 7, "device_type": "cpu", "verbose": -1}, ds, num_boost_round=5
    )
    b1 = flc.train(
        {
            "objective": "regression",
            "boosting": "rf",
            "extra_trees": True,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "num_leaves": 15,
            "device_type": "cpu",
            "verbose": -1,
        },
        ds,
        num_boost_round=7,
    )
    b2 = flc.train(
        {"objective": "regression", "num_leaves": 15, "device_type": "cpu", "verbose": -1}, ds, num_boost_round=9
    )

    merged = flc.merge_boosters([b0, b1, b2], weights=[0.3, 0.7, 0.0], intercept=-1.25)
    assert merged.num_trees() == 5 + 7  # b2 (9 trees) was pruned completely
    expected = 0.3 * b0.predict(X[:64]) + 0.7 * b1.predict(X[:64]) - 1.25
    np.testing.assert_allclose(merged.predict(X[:64]), expected, rtol=1e-11, atol=1e-11)

    # All-zero weights produce a single constant tree equal to intercept.
    const_bst = flc.merge_boosters([b0, b1], weights=[0.0, 0.0], intercept=3.5)
    assert const_bst.num_trees() == 1
    np.testing.assert_allclose(const_bst.predict(X[:32]), np.full(32, 3.5), rtol=1e-12, atol=1e-12)


def test_native_selectors_ridge_logistic_caruana():
    """Native C++ Non-Negative Ridge, Non-Negative Logistic, and Caruana Greedy recover sparse ground truth."""
    rng = np.random.default_rng(99)
    n = 600
    a = rng.standard_normal(n)
    b = rng.standard_normal(n)
    c = rng.standard_normal(n)
    X_oof = np.column_stack([a, -a + 0.1 * c, b, 2.0 * c])
    y_reg = 0.4 * a + 0.6 * b + 2.0

    w_r, b_r = flc.fit_non_negative_ridge(X_oof, y_reg, alpha=0.0, fit_intercept=True, simplex=False)
    np.testing.assert_allclose(w_r, [0.4, 0.0, 0.6, 0.0], atol=1e-5)
    assert abs(b_r - 2.0) < 1e-5

    w_rs, b_rs = flc.fit_non_negative_ridge(X_oof, y_reg, alpha=0.0, fit_intercept=True, simplex=True)
    assert np.isclose(np.sum(w_rs), 1.0, atol=1e-9)
    assert np.all(w_rs >= 0.0)
    np.testing.assert_allclose(w_rs, [0.4, 0.0, 0.6, 0.0], atol=1e-4)
    assert abs(b_rs - 2.0) < 1e-4

    y_bin = (1.2 * a + 0.8 * b - 0.5 > 0.0).astype(np.float64)
    w_l, b_l = flc.fit_non_negative_logistic(X_oof, y_bin, alpha=1e-2, fit_intercept=True)
    assert w_l[0] > 0.5
    assert w_l[2] > 0.3
    assert w_l[1] == 0.0
    assert b_l < 0.0

    w_c, loss_c = flc.fit_caruana_greedy(np.column_stack([a + 0.2 * c, a - 0.2 * c, -a]), a, metric="mse", max_steps=20)
    assert np.isclose(w_c[0] + w_c[1], 1.0, atol=1e-9)
    assert w_c[2] == 0.0
    assert loss_c < 1e-6


@cuda_only
@pytest.mark.parametrize("objective", ["regression", "binary"])
@pytest.mark.parametrize("extra_trees", [False, True])
def test_cuda_ensemble_rf_and_ert_exact_oof_parity(objective, extra_trees):
    """CUDAEnsembleTrainer supports boosting='rf' (RF & ERT) with exact OOF and valid_metrics parity."""
    task = "binary" if objective == "binary" else "regression"
    X, y = _make_synthetic(n=600, f=10, task=task, seed=71)
    fids = (np.arange(len(y)) % 4).astype(np.uint8)
    params = {
        "objective": objective,
        "boosting": "rf",
        "extra_trees": extra_trees,
        "device_type": "cuda",
        "max_depth": 6,
        "num_leaves": 31,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.75,
        "min_data_in_leaf": 5,
        "verbose": -1,
    }
    ens = flc.Ensemble(params=params, members=flc.Bags(4, base_seed=12), num_boost_round=12).fit(
        X, y, fold_ids=fids, return_oof=True, oof_raw_score=False
    )
    assert len(ens.boosters_) == 4
    assert ens.oof_predictions_ is not None
    for fold_idx, bst in enumerate(ens.boosters_):
        mask = fids == fold_idx
        expected = bst.predict(X[mask])
        np.testing.assert_allclose(ens.oof_predictions_[mask], expected, rtol=1e-10, atol=1e-10)

    # Merged booster matches uniform mean of RF/ERT members (note: RF raw_score=True is unaveraged sum,
    # whereas ConvertRawToPrediction divides by num_trees before ConvertOutput).
    merged = ens.to_booster()
    expected_test = np.mean([b.predict(X[:64], raw_score=True) / b.num_trees() for b in ens.boosters_], axis=0)
    np.testing.assert_allclose(merged.predict(X[:64], raw_score=True), expected_test, rtol=1e-10, atol=1e-10)
    if objective == "regression":
        expected_pred = np.mean([b.predict(X[:64]) for b in ens.boosters_], axis=0)
        np.testing.assert_allclose(merged.predict(X[:64]), expected_pred, rtol=1e-10, atol=1e-10)


@cuda_only
def test_cuda_ensemble_heterogeneous_gbdt_dart_rf_ert_in_one_call():
    """One CUDAEnsembleTrainer call trains GBDT + Extra-Trees GBDT + DART + RF + ERT concurrently and merges them."""
    X, y = _make_synthetic(n=600, f=10, task="regression", seed=123)
    members = [
        {"boosting": "gbdt", "num_leaves": 15, "learning_rate": 0.1},
        {"boosting": "gbdt", "extra_trees": True, "num_leaves": 31, "learning_rate": 0.08},
        {"boosting": "dart", "num_leaves": 15, "learning_rate": 0.1, "drop_rate": 0.1},
        {"boosting": "rf", "num_leaves": 31, "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.7},
        {
            "boosting": "rf",
            "extra_trees": True,
            "num_leaves": 63,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
        },
    ]
    ens = flc.Ensemble(
        params={"objective": "regression", "device_type": "cuda", "verbose": -1},
        members=members,
        pack="bucketed",
        num_boost_round=15,
    ).fit(X, y)
    assert len(ens.boosters_) == 5
    w = [0.25, 0.25, 0.0, 0.2, 0.3]
    merged = ens.to_booster(weights=w, intercept=0.5)
    # Member 2 (DART, 15 trees) had weight 0 -> pruned!
    assert merged.num_trees() == 4 * 15
    expected = 0.5 + sum(wi * bi.predict(X[:64]) for wi, bi in zip(w, ens.boosters_, strict=True))
    np.testing.assert_allclose(merged.predict(X[:64]), expected, rtol=1e-10, atol=1e-10)


@cuda_only
@pytest.mark.parametrize(("task", "selector"), [("regression", "nn_ridge"), ("binary", "nn_logistic")])
@pytest.mark.parametrize("batch_mode", ["by_family", "all_at_once"])
def test_diverse_ensemble_end_to_end_and_single_booster_export(task, selector, batch_mode):
    """DiverseEnsemble fits GBDT/ET/DART/RF/ERT, selects a sparse subset, and compiles to one native Booster."""
    X, y = _make_synthetic(n=800, f=10, task=task, seed=2026)
    X_tr, X_te = X[:600], X[600:]
    y_tr = y[:600]

    ens = flc.DiverseEnsemble(
        task=task,
        preset="fast",
        nfold=3,
        num_boost_round=30,
        early_stopping_rounds=10,
        selector=selector,
        include_oblique=False,
        batch_mode=batch_mode,
        device_type="cuda",
        seed=42,
    ).fit(X_tr, y_tr)

    assert ens.selection_ is not None
    assert ens.selection_.n_selected >= 1
    assert ens.total_trees_trained_ > 0
    assert ens.selected_trees_ <= ens.total_trees_trained_

    bst = ens.to_booster()
    preds_ens = ens.predict(X_te)
    preds_bst = bst.predict(X_te)
    np.testing.assert_allclose(preds_ens, preds_bst, rtol=1e-11, atol=1e-11)

    # Switching selectors on cached OOF works cleanly without retraining.
    for alt in (
        ["best", "mean", "top_k", "caruana", "nn_ridge_simplex"]
        if task == "regression"
        else ["best", "mean", "prob_mean", "rank_mean", "caruana", "nn_ridge", "nn_logistic_simplex"]
    ):
        sel = ens.select(method=alt)
        assert sel.n_selected >= 1
        p = ens.predict(X_te)
        assert p.shape == (len(X_te),)
        assert np.all(np.isfinite(p))


@cuda_only
@pytest.mark.parametrize("extra_trees", [False, True])
def test_cuda_ensemble_rf_bagging_fold_ids_no_stale_grad_cache(extra_trees):
    """Regression test: RF/ERT with bagging_fraction < 1 and fold_ids must not reuse stale forest_count_hist codes."""
    X, y = _make_synthetic(n=1200, f=12, task="binary", seed=314)
    fids = (np.arange(len(y)) % 4).astype(np.uint8)
    params = {
        "objective": "binary",
        "boosting": "rf",
        "extra_trees": extra_trees,
        "device_type": "cuda",
        "max_depth": 8,
        "num_leaves": 63,
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
        "feature_fraction": 0.7,
        "min_data_in_leaf": 10,
        "verbose": -1,
    }
    ens = flc.Ensemble(params=params, members=flc.Bags(4, base_seed=7), num_boost_round=30).fit(
        X, y, fold_ids=fids, return_oof=True, oof_raw_score=False
    )
    oof_p = np.clip(ens.oof_predictions_, 1e-12, 1.0 - 1e-12)
    logloss = float(-np.mean(y * np.log(oof_p) + (1.0 - y) * np.log(1.0 - oof_p)))
    # Before the forest_count_hist fix, stale gradient cache corrupted binary RF leaves to ~-2140 and logloss > 0.75.
    assert logloss < 0.55, f"RF/ERT binary logloss too high ({logloss:.4f}); possible stale gradient cache"
    for bst in ens.boosters_:
        raw_avg = bst.predict(X[:64], raw_score=True) / bst.num_trees()
        assert np.all(np.isfinite(raw_avg))
        assert float(np.max(np.abs(raw_avg))) < 10.0


@cuda_only
def test_cuda_ensemble_categorical_high_leaves_bynode_async():
    """Regression test: categorical bitsets + StartTrainAsync sync fallback must not race across non-blocking streams."""
    rng = np.random.default_rng(777)
    n = 1500
    x_num = rng.standard_normal((n, 6)).astype(np.float32)
    x_cat = np.column_stack([rng.integers(0, k, size=n) for k in (5, 12, 20, 8)]).astype(np.float32)
    X = np.hstack([x_num, x_cat])
    cat_cols = [6, 7, 8, 9]
    signal = 1.2 * x_num[:, 0] - 0.9 * x_num[:, 1] + (x_cat[:, 0] > 2) * 0.8 - (x_cat[:, 1] % 3 == 0) * 0.7
    y = (signal + 0.5 * rng.standard_normal(n) > 0.0).astype(np.float32)
    fids = (np.arange(n) % 4).astype(np.uint8)

    # Exercises both categorical bitset kernels on multiclass_exec_stream and high-leaf / bynode sync fallback.
    params = {
        "objective": "binary",
        "device_type": "cuda",
        "num_leaves": 511,
        "max_depth": -1,
        "min_data_in_leaf": 5,
        "feature_fraction_bynode": 0.7,
        "cat_random_search": 8,
        "learning_rate": 0.05,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, categorical_feature=cat_cols, params=params).construct()
    ens = flc.Ensemble(params=params, members=flc.Bags(4, base_seed=19), num_boost_round=15).fit(
        ds, fold_ids=fids, return_oof=True, oof_raw_score=False
    )
    assert ens.oof_predictions_ is not None
    assert np.all(np.isfinite(ens.oof_predictions_))
    oof_p = np.clip(ens.oof_predictions_, 1e-12, 1.0 - 1e-12)
    logloss = float(-np.mean(y * np.log(oof_p) + (1.0 - y) * np.log(1.0 - oof_p)))
    assert logloss < 0.60
