# coding: utf-8
"""Tests for RF/ERT in CUDAEnsembleTrainer, heterogeneous pruning/intercept merge, C++ selectors, and DiverseEnsemble."""

import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

import falcata as flc
from falcata.diverse_ensemble import _rank_normalize_cols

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
        # Iteration-range predict on RF Ensemble must average over the requested slice, not full num_trees.
        p_1 = ens.predict(X[:64], num_iteration=1)
        exp_1 = np.mean([b.predict(X[:64], num_iteration=1) for b in ens.boosters_], axis=0)
        np.testing.assert_allclose(p_1, exp_1, rtol=1e-10, atol=1e-10)
        p_slice = ens.predict(X[:64], start_iteration=2, num_iteration=3, members=True)
        exp_slice = np.column_stack([b.predict(X[:64], start_iteration=2, num_iteration=3) for b in ens.boosters_])
        np.testing.assert_allclose(p_slice, exp_slice, rtol=1e-10, atol=1e-10)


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
    # Verify RF/ERT members inside a mixed GBDT-base ensemble have average_output_=True (not unaveraged sum).
    for rf_idx in (3, 4):
        rf_bst = ens.boosters_[rf_idx]
        rf_pred = rf_bst.predict(X[:64])
        rf_raw_avg = rf_bst.predict(X[:64], raw_score=True) / rf_bst.num_trees()
        np.testing.assert_allclose(rf_pred, rf_raw_avg, rtol=1e-10, atol=1e-10)
        assert float(np.max(np.abs(rf_pred))) < 20.0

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


def test_rank_mean_tie_handling_and_intercept_only_prob_ensemble():
    """rank_mean assigns equal average ranks to ties, and intercept-only prob ensembles predict cleanly."""
    # Tied values must receive identical normalized ranks regardless of row order.
    mat = np.array([[1.0, 5.0], [2.0, 5.0], [2.0, 5.0], [3.0, 5.0]], dtype=np.float64)
    ranked = _rank_normalize_cols(mat)
    np.testing.assert_allclose(ranked[:, 0], [0.0, 0.5, 0.5, 1.0], atol=1e-12)
    np.testing.assert_allclose(ranked[:, 1], [0.5, 0.5, 0.5, 0.5], atol=1e-12)
    # Reversing rows produces exact reversed scores (permutation invariance).
    np.testing.assert_allclose(_rank_normalize_cols(mat[::-1])[::-1], ranked, atol=1e-12)

    # Anti-correlated OOF logits -> binary nn_ridge produces all-zero weights + intercept 0.5.
    oof = np.array([[1.1], [-1.1], [1.1], [-1.1]], dtype=np.float64)
    y = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    sel = flc.select_ensemble_weights(oof, y, task="binary", method="nn_ridge", alphas=[0.0])
    assert sel.n_selected == 0
    assert np.isclose(sel.intercept, 0.5, atol=1e-5)

    # Intercept-only probability prediction must not crash on empty booster lists.
    ens = flc.DiverseEnsemble(task="binary", nfold=2, num_boost_round=5, include_oblique=False)
    ens.selection_ = sel
    ens.raw_prob_boosters_ = []
    ens.oblique_prob_boosters_ = []
    X_dummy = np.zeros((5, 3), dtype=np.float32)
    probs = ens.predict(X_dummy)
    np.testing.assert_allclose(probs, np.full(5, 0.5), atol=1e-5)
    raw = ens.predict(X_dummy, raw_score=True)
    np.testing.assert_allclose(raw, np.zeros(5), atol=1e-4)

    # Weighted best/top_k selection must honor sample_weight (ignoring zero-weight rows).
    X_w = np.array([[0.0, 1.0], [10.0, 0.0]], dtype=np.float64)
    y_w = np.array([0.0, 0.0], dtype=np.float64)
    sw = np.array([1.0, 0.0], dtype=np.float64)
    sel_best = flc.select_ensemble_weights(X_w, y_w, task="regression", method="best", sample_weight=sw)
    np.testing.assert_allclose(sel_best.weights, [1.0, 0.0], atol=1e-12)
    assert sel_best.oof_metric == 0.0
    sel_top1 = flc.select_ensemble_weights(X_w, y_w, task="regression", method="top_k", top_k=1, sample_weight=sw)
    np.testing.assert_allclose(sel_top1.weights, [1.0, 0.0], atol=1e-12)

    # All-zero raw-space weights must compile an intercept-only constant Booster so to_booster() works cleanly.
    X_reg, y_reg = _make_synthetic(n=120, f=6, task="regression", seed=91)
    ens_zero = flc.DiverseEnsemble(
        task="regression",
        specs=[flc.ModelSpec(name="gbdt_small", params={"boosting": "gbdt", "num_leaves": 7})],
        nfold=2,
        num_boost_round=5,
        include_oblique=False,
        device_type="cpu",
    ).fit(X_reg, y_reg)
    # Negate OOF column so non-negative ridge sets weight=0 and fits only the intercept (mean of y_reg).
    ens_zero.oof_raw_ = -ens_zero.oof_raw_
    sel_z = ens_zero.select(method="nn_ridge", alphas=[0.0])
    assert sel_z.n_selected == 0
    bst_z = ens_zero.to_booster()
    assert bst_z.num_trees() == 1
    np.testing.assert_allclose(bst_z.predict(X_reg[:16]), np.full(16, sel_z.intercept), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ens_zero.predict(X_reg[:16]), bst_z.predict(X_reg[:16]), rtol=1e-12, atol=1e-12)


def test_ensemble_member_fold_ids_without_fold_ids_raises():
    """Passing member_fold_ids without fold_ids or mismatched fold_ids vs nfold must raise ValueError."""
    X, y = _make_synthetic(n=100, f=6, task="regression", seed=5)
    with pytest.raises(ValueError, match="member_fold_ids requires fold_ids"):
        flc.Ensemble(
            params={"objective": "regression", "device_type": "cpu", "verbose": -1},
            members=flc.Bags(2),
            num_boost_round=5,
        ).fit(X, y, member_fold_ids=[0, 1])

    fids_4 = (np.arange(len(y)) % 4).astype(np.int32)
    with pytest.raises(ValueError, match="expected nfold=3"):
        flc.DiverseEnsemble(
            task="regression",
            preset="fast",
            nfold=3,
            num_boost_round=5,
            include_oblique=False,
            batch_mode="all_at_once",
            device_type="cpu",
        ).fit(X, y, fold_ids=fids_4)


@cuda_only
def test_diverse_ensemble_oblique_dataframe_and_all_at_once_per_spec_patience():
    """Oblique + mixed categorical DataFrame path and per-spec early_stopping_rounds in all_at_once mode."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(404)
    n = 900
    df = pd.DataFrame(
        {
            "num0": rng.standard_normal(n).astype(np.float32),
            "num1": rng.standard_normal(n).astype(np.float32),
            "num2": rng.standard_normal(n).astype(np.float32),
            "num3": rng.standard_normal(n).astype(np.float32),
            "cat0": pd.Categorical(rng.choice(["a", "b", "c", "d"], size=n)),
        }
    )
    diag = 1.4 * (df["num0"] + df["num1"]) - 1.1 * (df["num2"] - df["num3"]) + (df["cat0"] == "a").astype(np.float32)
    y = (diag + 0.4 * rng.standard_normal(n) > 0.0).astype(np.float32)
    df_tr, df_te = df.iloc[:700].reset_index(drop=True), df.iloc[700:].reset_index(drop=True)
    y_tr = y[:700]

    specs = [
        flc.ModelSpec(
            name="raw_gbdt_es5",
            params={"boosting": "gbdt", "num_leaves": 15, "learning_rate": 0.1},
            early_stopping_rounds=5,
        ),
        flc.ModelSpec(
            name="raw_gbdt_no_es",
            params={"boosting": "gbdt", "num_leaves": 15, "learning_rate": 0.1},
            early_stopping_rounds=0,
        ),
        flc.ModelSpec(
            name="oblique_gbdt",
            params={"boosting": "gbdt", "num_leaves": 15, "learning_rate": 0.1},
            oblique=True,
            early_stopping_rounds=10,
        ),
    ]
    # Set ensemble-wide early_stopping_rounds=0 so only per-spec overrides trigger early stopping!
    det_params = {"cuda_plan": "auto,nonquant_deterministic:on"}
    ens_all = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        base_params=det_params,
        nfold=3,
        num_boost_round=40,
        early_stopping_rounds=0,
        selector="nn_logistic",
        include_oblique=True,
        oblique_projections=12,
        batch_mode="all_at_once",
        device_type="cuda",
        seed=42,
    ).fit(df_tr, y_tr)

    ens_fam = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        base_params=det_params,
        nfold=3,
        num_boost_round=40,
        early_stopping_rounds=0,
        selector="nn_logistic",
        include_oblique=True,
        oblique_projections=12,
        batch_mode="by_family",
        device_type="cuda",
        seed=42,
    ).fit(df_tr, y_tr)

    # Per-spec patience must produce identical OOF and test predictions across all_at_once and by_family!
    assert ens_all.oblique_pool_ is not None
    np.testing.assert_allclose(ens_all.oof_raw_, ens_fam.oof_raw_, rtol=1e-6, atol=1e-6)
    p_all = ens_all.predict(df_te)
    p_fam = ens_fam.predict(df_te)
    np.testing.assert_allclose(p_all, p_fam, rtol=1e-6, atol=1e-6)
    assert np.all((p_all > 0.0) & (p_all < 1.0))

    # Also exercise oblique-only selection (intercept routed to oblique_booster_ when raw_booster_ is None).
    ens_ob_only = flc.DiverseEnsemble(
        task="binary",
        specs=[specs[2]],
        nfold=3,
        num_boost_round=20,
        early_stopping_rounds=5,
        selector="nn_logistic",
        include_oblique=True,
        oblique_projections=12,
        device_type="cuda",
        seed=42,
    ).fit(df_tr, y_tr)
    assert ens_ob_only.raw_booster_ is None
    assert ens_ob_only.oblique_booster_ is not None
    p_ob = ens_ob_only.predict(df_te)
    assert p_ob.shape == (len(df_te),)
    assert np.all(np.isfinite(p_ob))


@cuda_only
def test_diverse_ensemble_base_params_rf_and_custom_sigmoid():
    """Verify inherited base_params boosting='rf' in all_at_once and non-default sigmoid with oblique margins."""
    X, y = _make_synthetic(n=600, f=8, task="binary", seed=515)
    X_tr, X_te = X[:450], X[450:]
    y_tr = y[:450]

    # 1. Custom specs inheriting boosting='rf' from base_params (or overriding via alias 'boosting_type')
    # must normalize RF OOF identically in all_at_once vs by_family.
    rf_specs = [
        flc.ModelSpec(
            name="rf_inherited",
            params={"num_leaves": 15, "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.7},
        ),
        flc.ModelSpec(
            name="rf_via_alias",
            params={
                "boosting_type": "rf",
                "num_leaves": 15,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "feature_fraction": 0.7,
            },
        ),
    ]
    base_rf = {"boosting": "rf", "min_data_in_leaf": 5}
    ens_all = flc.DiverseEnsemble(
        task="binary",
        specs=rf_specs,
        nfold=3,
        num_boost_round=12,
        early_stopping_rounds=5,
        selector="mean",
        include_oblique=False,
        batch_mode="all_at_once",
        base_params=base_rf,
        device_type="cuda",
        seed=17,
    ).fit(X_tr, y_tr)
    ens_fam = flc.DiverseEnsemble(
        task="binary",
        specs=rf_specs,
        nfold=3,
        num_boost_round=12,
        early_stopping_rounds=5,
        selector="mean",
        include_oblique=False,
        batch_mode="by_family",
        base_params=base_rf,
        device_type="cuda",
        seed=17,
    ).fit(X_tr, y_tr)
    np.testing.assert_allclose(ens_all.oof_raw_, ens_fam.oof_raw_, rtol=1e-6, atol=1e-6)
    assert float(np.max(np.abs(ens_all.oof_raw_))) < 10.0

    # Alias override (boosting_type='rf') must also override canonical base_params boosting='gbdt' in BOTH modes!
    alias_specs = [
        flc.ModelSpec(
            name="gbdt_base",
            params={"num_leaves": 15, "learning_rate": 0.05},
        ),
        flc.ModelSpec(
            name="rf_alias_override",
            params={
                "boosting_type": "rf",
                "num_leaves": 15,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "feature_fraction": 0.7,
            },
        ),
    ]
    ens_alias_fam = flc.DiverseEnsemble(
        task="binary",
        specs=alias_specs,
        nfold=3,
        num_boost_round=10,
        early_stopping_rounds=5,
        selector="mean",
        include_oblique=False,
        batch_mode="by_family",
        base_params={"boosting": "gbdt"},
        device_type="cuda",
        seed=31,
    ).fit(X_tr, y_tr)
    ens_alias_all = flc.DiverseEnsemble(
        task="binary",
        specs=alias_specs,
        nfold=3,
        num_boost_round=10,
        early_stopping_rounds=5,
        selector="mean",
        include_oblique=False,
        batch_mode="all_at_once",
        base_params={"boosting": "gbdt"},
        device_type="cuda",
        seed=31,
    ).fit(X_tr, y_tr)
    np.testing.assert_allclose(ens_alias_all.oof_raw_, ens_alias_fam.oof_raw_, rtol=1e-6, atol=1e-6)
    assert ens_alias_fam.family_stats_[1]["boosting"] == "rf"

    # 2. Non-default sigmoid multiplier must be preserved when combining raw and oblique Booster margins.
    sig_specs = [
        flc.ModelSpec(name="raw_gbdt", params={"boosting": "gbdt", "num_leaves": 15, "learning_rate": 0.08}),
        flc.ModelSpec(
            name="ob_gbdt", params={"boosting": "gbdt", "num_leaves": 15, "learning_rate": 0.08}, oblique=True
        ),
    ]
    ens_sig = flc.DiverseEnsemble(
        task="binary",
        specs=sig_specs,
        nfold=3,
        num_boost_round=15,
        early_stopping_rounds=0,
        selector="mean",
        include_oblique=True,
        oblique_projections=8,
        base_params={"sigmoid": 2.0},
        device_type="cuda",
        seed=23,
    ).fit(X_tr, y_tr)
    raw_margin = ens_sig.predict(X_te, raw_score=True)
    probs = ens_sig.predict(X_te, raw_score=False)
    expected_probs = 1.0 / (1.0 + np.exp(-2.0 * raw_margin))
    np.testing.assert_allclose(probs, expected_probs, rtol=1e-11, atol=1e-11)

    # 3. Conflicting per-spec sigmoid overrides must raise ValueError cleanly.
    with pytest.raises(ValueError, match="configure a shared 'sigmoid' in base_params"):
        flc.DiverseEnsemble(
            task="binary",
            specs=[flc.ModelSpec(name="bad_sig", params={"boosting": "gbdt", "sigmoid": 2.0})],
            nfold=2,
            num_boost_round=5,
            include_oblique=False,
            device_type="cuda",
        ).fit(X_tr, y_tr)

    # 4. Unsplit 1-leaf RF trees (large min_gain_to_split) with bagging must preserve learned root residuals.
    y_reg = (X_tr[:, 0] * 2.0 + 5.0).astype(np.float32)
    ens_unsplit = flc.Ensemble(
        params={
            "objective": "regression",
            "boosting": "rf",
            "device_type": "cuda",
            "bagging_fraction": 0.5,
            "bagging_freq": 1,
            "min_gain_to_split": 1e9,
            "verbose": -1,
        },
        members=flc.Bags(2, base_seed=3),
        num_boost_round=6,
    ).fit(X_tr, y_reg)
    # Because each bag's mean differs from the global init_score, preserved 1-leaf residuals differ from constant init_score.
    global_mean = float(np.mean(y_reg))
    preds_unsplit = ens_unsplit.predict(X_te[:8], members=True)
    assert np.all(np.isfinite(preds_unsplit))
    assert not np.allclose(preds_unsplit, global_mean, atol=1e-4)


@cuda_only
@pytest.mark.parametrize(
    ("num_leaves", "max_depth", "bynode", "extra_plan", "extra_params", "exact"),
    [
        (255, 10, 1.0, ",nonquant_deterministic:on", {}, True),
        (255, 10, 0.7, ",nonquant_deterministic:on", {}, True),
        (63, 6, 0.7, ",nonquant_deterministic:on", {}, True),  # device_levels / device_tree on sparse non-quantized
        (63, 6, 1.0, ",nonquant_deterministic:on,nonquant_fixed_prescale:off", {}, True),
        (63, 6, 1.0, ",nonquant_deterministic:on", {"max_bin": 511}, True),  # 16-bit bin type
        (63, 6, 1.0, ",nonquant_deterministic:on", {"gpu_use_dp": True}, True),  # double-precision hist table
        (63, 6, 1.0, ",nonquant_deterministic:off", {}, False),  # float-atomic sparse batched
    ],
)
def test_cuda_sparse_batched_nonquant_exact_parity(num_leaves, max_depth, bynode, extra_plan, extra_params, exact):
    """Non-quantized sparse batched level kernel matches sparse_batched_level:off across device_tree, bynode, and Ensemble."""
    rng = np.random.default_rng(2027)
    n = 8000  # large enough to launch multiple y-blocks per partition/leaf
    # Create a mixed sparse + categorical dataset (>85% zeros on several columns triggers sparse EFB bundles).
    X = rng.standard_normal((n, 14)).astype(np.float32)
    for col in (2, 3, 4, 5, 6, 7):
        mask = rng.random(n) < 0.90
        X[mask, col] = 0.0
    for col in (10, 11, 12, 13):
        X[:, col] = rng.integers(0, 15, size=n).astype(np.float32)
    cat_cols = [10, 11, 12, 13]
    signal = 1.3 * X[:, 0] - 0.9 * X[:, 2] + 1.1 * X[:, 5] + (X[:, 10] > 7) * 0.8
    y = (signal + 0.5 * rng.standard_normal(n) > 0.0).astype(np.float32)

    base = {
        "objective": "binary",
        "device_type": "cuda",
        "num_leaves": num_leaves,
        "max_depth": max_depth,
        "learning_rate": 0.08,
        "feature_fraction": 0.8,
        "feature_fraction_bynode": bynode,
        "min_data_in_leaf": 15,
        "verbose": -1,
        **extra_params,
    }
    p_on = {**base, "cuda_plan": f"auto,dense_rowdata:off{extra_plan}"}
    p_off = {**base, "cuda_plan": f"auto,dense_rowdata:off{extra_plan},sparse_batched_level:off"}
    ds_on = flc.Dataset(X, label=y, categorical_feature=cat_cols, params=p_on).construct()
    bst_on = flc.train(p_on, ds_on, num_boost_round=15)

    ds_off = flc.Dataset(X, label=y, categorical_feature=cat_cols, params=p_off).construct()
    bst_off = flc.train(p_off, ds_off, num_boost_round=15)

    pred_on = bst_on.predict(X[:256])
    pred_off = bst_off.predict(X[:256])
    if exact:
        np.testing.assert_allclose(pred_on, pred_off, rtol=1e-12, atol=1e-12)
    else:
        ll_on = float(
            -np.mean(
                y[:256] * np.log(np.clip(pred_on, 1e-12, 1.0 - 1e-12))
                + (1.0 - y[:256]) * np.log(np.clip(1.0 - pred_on, 1e-12, 1.0 - 1e-12))
            )
        )
        ll_off = float(
            -np.mean(
                y[:256] * np.log(np.clip(pred_off, 1e-12, 1.0 - 1e-12))
                + (1.0 - y[:256]) * np.log(np.clip(1.0 - pred_off, 1e-12, 1.0 - 1e-12))
            )
        )
        assert abs(ll_on - ll_off) < 1e-3

    # Verify concurrent multi-stream CUDAEnsembleTrainer parity on sparse data as well.
    if exact and not extra_params and num_leaves == 63 and bynode == 0.7:
        fids = (np.arange(n) % 4).astype(np.uint8)
        ens_on = flc.Ensemble(params=p_on, members=flc.Bags(4, base_seed=5), num_boost_round=15).fit(
            ds_on, fold_ids=fids, return_oof=True
        )
        ens_off = flc.Ensemble(params=p_off, members=flc.Bags(4, base_seed=5), num_boost_round=15).fit(
            ds_off, fold_ids=fids, return_oof=True
        )
        np.testing.assert_allclose(ens_on.oof_predictions_, ens_off.oof_predictions_, rtol=1e-12, atol=1e-12)


@cuda_only
def test_cuda_sparse_batched_nonquant_route_pin():
    """Confirm sparse non-quantized CUDA training activates sparse_batched_level and device_levels (fresh process for FALCATA_DEBUG)."""
    probe = r"""
import sys, numpy as np, falcata as flc
rng = np.random.default_rng(2027)
n = 8000
X = rng.standard_normal((n, 14)).astype(np.float32)
for col in (2, 3, 4, 5, 6, 7):
    X[rng.random(n) < 0.90, col] = 0.0
for col in (10, 11, 12, 13):
    X[:, col] = rng.integers(0, 15, size=n).astype(np.float32)
y = (X[:, 0] - X[:, 2] + (X[:, 10] > 7) > 0).astype(np.float32)
base = dict(
    objective="binary",
    device_type="cuda",
    num_leaves=63,
    max_depth=6,
    learning_rate=0.08,
    feature_fraction=0.8,
    feature_fraction_bynode=0.7,
    min_data_in_leaf=15,
    verbose=-1,
)
p_on = {**base, "cuda_plan": "auto,dense_rowdata:off"}
p_off = {**base, "cuda_plan": "auto,dense_rowdata:off,sparse_batched_level:off"}
flc.train(p_on, flc.Dataset(X, label=y, categorical_feature=[10, 11, 12, 13], params=p_on).construct(), num_boost_round=3)
sys.stderr.write("\n===SPLIT===\n")
sys.stderr.flush()
flc.train(p_off, flc.Dataset(X, label=y, categorical_feature=[10, 11, 12, 13], params=p_off).construct(), num_boost_round=3)
"""
    env = {**os.environ, "FALCATA_DEBUG": "diag"}
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=True)
    parts = proc.stderr.split("===SPLIT===")
    assert len(parts) == 2, proc.stderr
    out_on, out_off = parts
    assert "sparse=1 sparse_batched=1" in out_on, out_on
    assert "device_levels: 6 device-driven levels per tree" in out_on, out_on
    assert "fallback (sparse_layout)" not in out_on, out_on
    assert "device_tree: fallback (sparse_layout)" in out_off, out_off


@pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=cuda_only)])
@pytest.mark.parametrize(("ff", "ff_bynode"), [(1.0, 1.0), (0.75, 0.6)])
def test_ensemble_member_feature_masks_isolation_and_parity(device_type, ff, ff_bynode):
    """Per-member feature masks strictly isolate split features on CPU and GPU across ff=1.0 and bynode<1.0."""
    rng = np.random.default_rng(1337)
    n, n_raw, n_extra = 1200, 6, 6
    X_raw = rng.standard_normal((n, n_raw)).astype(np.float32)
    # Extra columns carry a much stronger linear signal so any leak would immediately split on them.
    X_extra = rng.standard_normal((n, n_extra)).astype(np.float32)
    y = (1.0 * X_raw[:, 0] - 0.8 * X_raw[:, 1] + 5.0 * X_extra[:, 0] - 4.0 * X_extra[:, 1] > 0.0).astype(np.float32)
    X_all = np.hstack([X_raw, X_extra])

    masks = np.zeros((4, n_raw + n_extra), dtype=np.uint8)
    masks[0, :n_raw] = 1  # raw only
    masks[1, n_raw:] = 1  # extra only
    masks[2, :] = 1  # all features
    masks[3, :n_raw] = 1  # raw only (different tree shape to test pack='bucketed' permutation)

    base = {
        "objective": "binary",
        "device_type": device_type,
        "learning_rate": 0.08,
        "feature_fraction": ff,
        "feature_fraction_bynode": ff_bynode,
        "min_data_in_leaf": 15,
        "verbose": -1,
    }
    member_specs = [
        {"num_leaves": 31, "max_depth": 6, "feature_fraction_seed": 11},
        {"num_leaves": 15, "max_depth": 4, "feature_fraction_seed": 22},
        {"num_leaves": 63, "max_depth": 7, "feature_fraction_seed": 33},
        {"num_leaves": 15, "max_depth": 5, "feature_fraction_seed": 44},
    ]
    ens = flc.Ensemble(params=base, members=member_specs, pack="bucketed", num_boost_round=15).fit(
        X_all, y, member_feature_masks=masks
    )
    imp0 = ens.boosters_[0].feature_importance(importance_type="split")
    imp1 = ens.boosters_[1].feature_importance(importance_type="split")
    imp2 = ens.boosters_[2].feature_importance(importance_type="split")
    imp3 = ens.boosters_[3].feature_importance(importance_type="split")

    assert imp0[n_raw:].sum() == 0
    assert imp0[:n_raw].sum() > 0
    assert imp1[:n_raw].sum() == 0
    assert imp1[n_raw:].sum() > 0
    assert imp2[n_raw:].sum() > 0
    assert imp3[n_raw:].sum() == 0
    assert imp3[:n_raw].sum() > 0

    # Exact parity against standalone Dataset built with only X_raw when ff == 1.0 and ff_bynode == 1.0.
    if ff == 1.0 and ff_bynode == 1.0:
        p_standalone = {**base, **member_specs[0]}
        ds_raw_only = flc.Dataset(X_raw, label=y, params=p_standalone).construct()
        bst_ref = flc.train(p_standalone, ds_raw_only, num_boost_round=15)
        pred_masked = ens.boosters_[0].predict(X_all[:200])
        pred_ref = bst_ref.predict(X_raw[:200])
        np.testing.assert_allclose(pred_masked, pred_ref, rtol=1e-6, atol=1e-6)

    # Reject wrong mask shape and all-zero masks cleanly.
    with pytest.raises(ValueError, match="member_feature_masks must have shape"):
        flc.Ensemble(params=base, members=member_specs, num_boost_round=2).fit(
            X_all, y, member_feature_masks=np.ones((4, n_raw), dtype=np.uint8)
        )
    bad_masks = masks.copy()
    bad_masks[0, :] = 0
    with pytest.raises(flc.basic.FalcataError, match="excludes all valid dataset features"):
        flc.Ensemble(params=base, members=member_specs, num_boost_round=2).fit(X_all, y, member_feature_masks=bad_masks)


def test_oblique_pool_multiscale_densities_and_roundtrip(tmp_path):
    """ObliquePool supports multi-scale density tuples with deterministic save/load parity."""
    rng = np.random.default_rng(77)
    X = rng.standard_normal((500, 12)).astype(np.float32)
    pool = flc.ObliquePool(num_projections=90, density=(2.0, 3.0, 5.0), seed=123)
    X_aug = pool.fit_transform(X)
    assert X_aug.shape == (500, 12 + 90)
    assert pool.density == (2.0, 3.0, 5.0)
    assert pool.feature_idx_ is not None
    # Higher density chunk (last 30 projections) should average more terms per projection than density=2 chunk.
    mean_d2 = float(np.mean([len(idx) for idx in pool.feature_idx_[:30]]))
    mean_d5 = float(np.mean([len(idx) for idx in pool.feature_idx_[60:]]))
    assert mean_d5 > mean_d2

    path = tmp_path / "multiscale_pool.json"
    pool.save(path)
    loaded = flc.ObliquePool.load(path)
    assert loaded.density == (2.0, 3.0, 5.0)
    np.testing.assert_allclose(loaded.transform(X[:64]), X_aug[:64], rtol=1e-12, atol=1e-12)


@cuda_only
@pytest.mark.parametrize("batch_mode", ["by_family", "all_at_once"])
def test_diverse_ensemble_unified_dataset_and_single_booster_with_oblique(batch_mode):
    """Raw and oblique families share ONE GPU Dataset via feature masks and compile into ONE unified Booster."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(314)
    n = 1200
    X_num = rng.standard_normal((n, 6)).astype(np.float32)
    cat_col = pd.Categorical(rng.integers(0, 6, size=n))
    df = pd.DataFrame(X_num, columns=[f"f{i}" for i in range(6)])
    df["cat0"] = cat_col
    # Mix an oblique linear signal and a categorical signal so both raw and oblique families contribute.
    z = 1.4 * (X_num[:, 0] + X_num[:, 1] - X_num[:, 2]) + (cat_col.codes >= 3) * 1.2
    y = (z + 0.5 * rng.standard_normal(n) > 0.0).astype(np.float32)

    specs = [
        flc.ModelSpec(
            name="raw_gbdt",
            params={"boosting": "gbdt", "num_leaves": 31, "max_depth": 5, "learning_rate": 0.08},
            oblique=False,
        ),
        flc.ModelSpec(
            name="ob_gbdt",
            params={"boosting": "gbdt", "num_leaves": 31, "max_depth": 5, "learning_rate": 0.08},
            oblique=True,
        ),
    ]
    ens = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        nfold=3,
        num_boost_round=25,
        early_stopping_rounds=10,
        selector="mean",
        include_oblique=True,
        oblique_projections=24,
        oblique_density=(2.0, 4.0),
        batch_mode=batch_mode,
        device_type="cuda",
        seed=9,
    ).fit(df.iloc[:1000], y[:1000])

    # Single unified Dataset (no separate oblique Dataset build).
    assert ens.timings_["oblique_dataset_build_s"] == 0.0
    assert ens.oblique_pool_ is not None
    n_raw = df.shape[1]
    # Raw family boosters must NEVER split on oblique columns (>= n_raw).
    for bst in ens.family_boosters_[0]:
        imp = bst.feature_importance(importance_type="split")
        assert imp[n_raw:].sum() == 0
        assert imp[:n_raw].sum() > 0
    # Oblique family boosters should use oblique columns.
    assert sum(bst.feature_importance(importance_type="split")[n_raw:].sum() for bst in ens.family_boosters_[1]) > 0

    # Both raw + oblique selected -> still compiles into ONE unified native Booster with embedded ObliquePool!
    assert ens.selected_uses_oblique_ is True
    unified_bst = ens.to_booster()
    assert unified_bst.has_oblique_pool is True
    assert unified_bst.oblique_pool_info() == (n_raw, 24)
    X_val = df.iloc[1000:]
    p_ens = ens.predict(X_val)
    p_bst = unified_bst.predict(X_val)
    np.testing.assert_allclose(p_ens, p_bst, rtol=1e-12, atol=1e-12)
    # Single-file serialization round-trip (text model -> reload -> raw X_val predict, zero sidecar!)
    reloaded_bst = flc.Booster(model_str=unified_bst.model_to_string())
    assert reloaded_bst.has_oblique_pool is True
    np.testing.assert_allclose(reloaded_bst.predict(X_val), p_ens, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(reloaded_bst.predict(X_val, validate_features=True), p_ens, rtol=1e-12, atol=1e-12)

    # Verify legacy pickled DiverseEnsemble objects (missing unified_booster_) still predict identically.
    saved_unified = ens.unified_booster_
    del ens.unified_booster_
    np.testing.assert_allclose(ens.predict(X_val), p_ens, rtol=1e-12, atol=1e-12)
    with pytest.raises(flc.basic.FalcataError, match="Legacy DiverseEnsemble"):
        ens.to_booster()
    ens.unified_booster_ = saved_unified

    # Force a raw-only selection by replacing the oblique OOF with noise so best/prob paths unconditionally
    # exercise the raw-only zero-term embedded pool optimization and width validation!
    assert ens.oof_raw_ is not None
    ens.oof_raw_[:, 1] = 0.0
    ens.select(method="best")
    assert ens.selected_uses_oblique_ is False
    p_raw_only = ens.predict(X_val)
    p_bst_raw = ens.to_booster().predict(X_val)
    np.testing.assert_allclose(p_raw_only, p_bst_raw, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ens.predict(X_val, validate_features=True), p_raw_only, rtol=1e-12, atol=1e-12)
    with pytest.raises((ValueError, flc.basic.FalcataError), match="number of features in data"):
        ens.predict(X_val.iloc[:, 1:])

    # Also test probability-space raw-only path + width validation + validate_features=True (nn_ridge uses prob space on binary).
    ens.select(method="nn_ridge")
    assert ens.selected_uses_oblique_ is False
    p_prob = ens.predict(X_val)
    assert p_prob.shape == (len(X_val),)
    np.testing.assert_allclose(ens.predict(X_val, validate_features=True), p_prob, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="number of features in data"):
        ens.predict(X_val.iloc[:, 1:])

    # Verify legacy pickled DiverseEnsemble in probability space (raw boosters trained on raw-width X,
    # oblique boosters trained on augmented X_ob, without _unified_feature_space_).
    raw_only_bst = flc.train(
        {"objective": "binary", "device_type": "cpu", "num_leaves": 7, "verbose": -1},
        flc.Dataset(df.iloc[:1000], label=y[:1000]),
        num_boost_round=5,
    )
    ob_bst = ens.family_boosters_[1][0]
    saved_flag = ens._unified_feature_space_
    saved_raw_prob = ens.raw_prob_boosters_
    saved_ob_prob = ens.oblique_prob_boosters_
    del ens._unified_feature_space_
    ens.raw_prob_boosters_ = [(raw_only_bst, 0.4)]
    ens.oblique_prob_boosters_ = [(ob_bst, 0.6)]
    p_legacy_prob = ens.predict(X_val)
    expected_legacy = np.clip(
        0.4 * raw_only_bst.predict(X_val)
        + 0.6 * ob_bst.predict(ens.transform_features(X_val))
        + ens.selection_.intercept,
        1e-15,
        1.0 - 1e-15,
    )
    np.testing.assert_allclose(p_legacy_prob, expected_legacy, rtol=1e-12, atol=1e-12)
    ens._unified_feature_space_ = saved_flag
    ens.raw_prob_boosters_ = saved_raw_prob
    ens.oblique_prob_boosters_ = saved_ob_prob


@cuda_only
def test_ensemble_all_ones_mask_matches_unmasked_rng_and_mixed_shared_sampling():
    """All-ones mask preserves bit-identical feature_fraction<1 sampling vs no mask, and mixed masks degrade shared_per_iter cleanly."""
    X, y = _make_synthetic(n=1000, f=10, task="binary", seed=616)
    base = {
        "objective": "binary",
        "device_type": "cuda",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "num_leaves": 31,
        "max_depth": 5,
        "learning_rate": 0.08,
        "feature_fraction": 0.7,
        "feature_fraction_seed": 99,
        "min_data_in_leaf": 15,
        "verbose": -1,
    }
    ens_none = flc.Ensemble(params=base, members=flc.Bags(3, base_seed=7), num_boost_round=15).fit(X, y)
    ones = np.ones((3, X.shape[1]), dtype=np.uint8)
    ens_ones = flc.Ensemble(params=base, members=flc.Bags(3, base_seed=7), num_boost_round=15).fit(
        X, y, member_feature_masks=ones
    )
    for b0, b1 in zip(ens_none.boosters_, ens_ones.boosters_, strict=True):
        np.testing.assert_allclose(b0.predict(X[:128]), b1.predict(X[:128]), rtol=1e-12, atol=1e-12)

    # Heterogeneous masks with feature_sampling="shared_per_iter" fall back cleanly to per-member sampling.
    mixed = np.ones((3, X.shape[1]), dtype=np.uint8)
    mixed[0, 5:] = 0
    ens_mixed = flc.Ensemble(
        params=base,
        members=flc.Bags(3, base_seed=7),
        feature_sampling="shared_per_iter",
        num_boost_round=10,
    ).fit(X, y, member_feature_masks=mixed)
    assert ens_mixed.cost_report()["shared_feature_sampling"] is False
    assert ens_mixed.boosters_[0].feature_importance(importance_type="split")[5:].sum() == 0


def test_diverse_ensemble_preserves_float64_raw_precision_and_rejects_masked_forced_splits(tmp_path):
    """Unified oblique dataset preserves float64 raw precision and rejects forced splits on excluded columns."""
    rng = np.random.default_rng(909)
    n = 400
    # Values 1e9 vs 1e9+1 collapse to identical float32 values; preserving float64 keeps exact separability.
    flag = (rng.random(n) > 0.5).astype(np.float64)
    X = np.column_stack(
        [
            1_000_000_000.0 + flag,
            rng.standard_normal(n),
            rng.standard_normal(n),
        ]
    ).astype(np.float64)
    y = flag.astype(np.float32)
    specs = [
        flc.ModelSpec(name="raw", params={"num_leaves": 7, "learning_rate": 0.2}, oblique=False),
        flc.ModelSpec(name="ob", params={"num_leaves": 7, "learning_rate": 0.2}, oblique=True),
    ]
    ens = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        nfold=3,
        num_boost_round=15,
        early_stopping_rounds=0,
        include_oblique=True,
        oblique_projections=6,
        device_type="cpu",
        seed=7,
    ).fit(X, y)
    preds = ens.predict(X)
    acc = float(np.mean((preds > 0.5) == (y > 0.5)))
    assert acc > 0.99

    # CPU forcedsplits_filename targeting an excluded feature must be rejected cleanly.
    fs_path = tmp_path / "forced.json"
    fs_path.write_text('{"feature": 2, "threshold": 0.0}')
    masks = np.array([[1, 1, 0], [1, 1, 1]], dtype=np.uint8)
    with pytest.raises(flc.basic.FalcataError, match="excluded by member feature mask"):
        flc.Ensemble(
            params={"objective": "binary", "device_type": "cpu", "forcedsplits_filename": str(fs_path), "verbose": -1},
            members=[{"num_leaves": 7}, {"num_leaves": 7}],
            num_boost_round=3,
        ).fit(X, y, member_feature_masks=masks)


@pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=cuda_only)])
def test_ensemble_2d_oof_groups_parity(device_type):
    """member_oof_groups produces an exact (G, N) 2-D OOF matrix matching separate single-family CV runs."""
    X, y = _make_synthetic(n=600, f=10, task="binary", seed=515)
    nfold = 4
    fids = (np.arange(len(y)) % nfold).astype(np.uint8)
    base = {
        "objective": "binary",
        "device_type": device_type,
        "learning_rate": 0.08,
        "min_data_in_leaf": 15,
        "verbose": -1,
    }
    if device_type == "cuda":
        base["cuda_plan"] = "auto,nonquant_deterministic:on"

    fam_specs = [
        {"boosting": "gbdt", "num_leaves": 15, "max_depth": 4, "num_iterations": 20},
        {"boosting": "gbdt", "num_leaves": 31, "max_depth": 6, "num_iterations": 25},
        {
            "boosting": "rf",
            "num_leaves": 31,
            "max_depth": 6,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "num_iterations": 15,
        },
    ]
    members = []
    m_fids = []
    m_grps = []
    for g, sp in enumerate(fam_specs):
        for f in range(nfold):
            ov = dict(sp)
            ov["bagging_seed"] = 100 + g * 20 + f
            ov["feature_fraction_seed"] = 100 + g * 20 + f
            members.append(ov)
            m_fids.append(f)
            m_grps.append(g)

    ens_multi = flc.Ensemble(params=base, members=members, pack="bucketed", num_boost_round=25).fit(
        X,
        y,
        fold_ids=fids,
        member_fold_ids=m_fids,
        member_oof_groups=m_grps,
        early_stopping_rounds=0,
        return_oof=True,
        oof_raw_score=True,
    )
    assert ens_multi.oof_predictions_ is not None
    assert ens_multi.oof_predictions_.shape == (len(fam_specs), len(y))

    for g in range(len(fam_specs)):
        sub_members = members[g * nfold : (g + 1) * nfold]
        ens_ref = flc.Ensemble(params=base, members=sub_members, num_boost_round=25).fit(
            X,
            y,
            fold_ids=fids,
            member_fold_ids=list(range(nfold)),
            early_stopping_rounds=0,
            return_oof=True,
            oof_raw_score=True,
        )
        assert ens_ref.oof_predictions_ is not None
        np.testing.assert_allclose(ens_multi.oof_predictions_[g], ens_ref.oof_predictions_, rtol=1e-10, atol=1e-10)

    # Validation error checks.
    with pytest.raises(ValueError, match="member_oof_groups length"):
        flc.Ensemble(params=base, members=members, num_boost_round=2).fit(
            X, y, fold_ids=fids, member_fold_ids=m_fids, member_oof_groups=[0, 1], return_oof=True
        )
    with pytest.raises(ValueError, match="member_oof_groups requires fold_ids"):
        flc.Ensemble(params=base, members=members, num_boost_round=2).fit(X, y, member_oof_groups=m_grps)


@cuda_only
def test_cuda_ensemble_dynamic_slot_work_stealing_and_2d_oof():
    """Heterogeneous K=24 (>16 slots) dynamic work-stealing produces bit-exact 2-D OOF and eliminates post-hoc OOF predict."""
    X, y = _make_synthetic(n=800, f=10, task="binary", seed=808)
    nfold = 4
    fids = (np.arange(len(y)) % nfold).astype(np.uint8)
    base = {
        "objective": "binary",
        "device_type": "cuda",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "learning_rate": 0.1,
        "min_data_in_leaf": 15,
        "verbose": -1,
    }
    # 6 heterogeneous families x 4 folds = 24 members (> 16 concurrent GPU slots) with varied max_iters & shapes.
    specs = [
        flc.ModelSpec(name="short_d3_a", params={"num_leaves": 7, "max_depth": 3}, num_boost_round=8),
        flc.ModelSpec(
            name="short_d3_b", params={"num_leaves": 7, "max_depth": 3, "feature_fraction": 0.8}, num_boost_round=10
        ),
        flc.ModelSpec(name="med_d5_a", params={"num_leaves": 31, "max_depth": 5}, num_boost_round=20),
        flc.ModelSpec(
            name="med_d5_b", params={"num_leaves": 31, "max_depth": 5, "extra_trees": True}, num_boost_round=25
        ),
        flc.ModelSpec(name="deep_d7_a", params={"num_leaves": 63, "max_depth": 7}, num_boost_round=35),
        flc.ModelSpec(
            name="deep_d7_b", params={"num_leaves": 63, "max_depth": 7, "feature_fraction": 0.7}, num_boost_round=35
        ),
    ]
    ens_all = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        base_params=base,
        nfold=nfold,
        early_stopping_rounds=10,
        include_oblique=False,
        batch_mode="all_at_once",
        device_type="cuda",
        seed=19,
    ).fit(X, y, fold_ids=fids)

    ens_fam = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        base_params=base,
        nfold=nfold,
        early_stopping_rounds=10,
        include_oblique=False,
        batch_mode="by_family",
        device_type="cuda",
        seed=19,
    ).fit(X, y, fold_ids=fids)

    assert ens_all.oof_raw_ is not None
    assert ens_fam.oof_raw_ is not None
    assert all(st["oof_predict_s"] == 0.0 for st in ens_all.family_stats_)
    np.testing.assert_allclose(ens_all.oof_raw_, ens_fam.oof_raw_, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=cuda_only)])
def test_ensemble_2d_oof_early_stopping_matches_independent_booster_predict(device_type):
    """Native 2-D OOF with per-fold early stopping, RF, and bagging matches independent booster.predict ground truth."""
    X, y = _make_synthetic(n=800, f=10, task="binary", seed=919)
    nfold = 3
    fids = (np.arange(len(y)) % nfold).astype(np.uint8)
    base = {
        "objective": "binary",
        "device_type": device_type,
        "learning_rate": 0.15,
        "min_data_in_leaf": 15,
        "verbose": -1,
    }
    fam_specs = [
        {"boosting": "gbdt", "num_leaves": 15, "max_depth": 4, "bagging_fraction": 0.8, "bagging_freq": 1},
        {"boosting": "rf", "num_leaves": 31, "max_depth": 6, "bagging_fraction": 0.8, "bagging_freq": 1},
    ]
    members, m_fids, m_grps = [], [], []
    for g, sp in enumerate(fam_specs):
        for f in range(nfold):
            ov = dict(sp)
            ov["bagging_seed"] = 300 + g * 10 + f
            ov["feature_fraction_seed"] = 300 + g * 10 + f
            members.append(ov)
            m_fids.append(f)
            m_grps.append(g)

    ens = flc.Ensemble(params=base, members=members, pack="bucketed", num_boost_round=40).fit(
        X,
        y,
        fold_ids=fids,
        member_fold_ids=m_fids,
        member_oof_groups=m_grps,
        early_stopping_rounds=5,
        early_stopping_mode="per_fold",
        return_oof=True,
        oof_raw_score=True,
    )
    assert ens.oof_predictions_ is not None
    assert ens.oof_predictions_.shape == (2, len(y))
    # Verify per-fold early stopping actually stopped at least one GBDT fold before round 40.
    assert any(0 < ens.best_iterations_[f] < 40 for f in range(nfold))

    # Compare every group and fold directly against independent Booster.predict() ground truth.
    for g, sp in enumerate(fam_specs):
        is_rf = sp["boosting"] == "rf"
        for f in range(nfold):
            mask = fids == f
            bst = ens.boosters_[g * nfold + f]
            num_it = bst.best_iteration if bst.best_iteration > 0 else bst.num_trees()
            ref_raw = np.asarray(bst.predict(X[mask], raw_score=True, num_iteration=num_it), dtype=np.float64)
            if is_rf and num_it > 0:
                ref_raw = ref_raw / float(num_it)
            np.testing.assert_allclose(ens.oof_predictions_[g, mask], ref_raw, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=cuda_only)])
def test_rf_breiman_leaves_calibration_and_parity(device_type):
    """Breiman log-odds RF leaves escape +-2 Newton saturation, beat Newton logloss, and match standalone vs Ensemble."""
    rng = np.random.default_rng(2026)
    n = 3000
    X = rng.standard_normal((n, 10)).astype(np.float32)
    # Cleanly separable signal where pure leaves should predict probability >> 0.88 (logit >> 2.0).
    signal = 2.5 * X[:, 0] - 2.0 * X[:, 1] + 1.5 * X[:, 2] * X[:, 3]
    y = (signal + 0.25 * rng.standard_normal(n) > 0.0).astype(np.float32)
    X_tr, y_tr, X_te, y_te = X[:2400], y[:2400], X[2400:], y[2400:]

    common = {
        "objective": "binary",
        "boosting": "rf",
        "device_type": device_type,
        "num_leaves": 127,
        "max_depth": -1,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "min_data_in_leaf": 5,
        "bagging_seed": 7,
        "feature_fraction_seed": 7,
        "verbose": -1,
    }
    p_newton = {**common, "rf_breiman_leaves": False}
    p_breiman = {**common, "rf_breiman_leaves": True, "rf_leaf_smoothing": 1.0}

    bst_newton = flc.train(p_newton, flc.Dataset(X_tr, label=y_tr, params=p_newton).construct(), num_boost_round=30)
    bst_breiman = flc.train(p_breiman, flc.Dataset(X_tr, label=y_tr, params=p_breiman).construct(), num_boost_round=30)

    raw_newton = bst_newton.predict(X_te, raw_score=True)
    raw_breiman = bst_breiman.predict(X_te, raw_score=True)
    # Standard Newton RF saturates near +-2.0 on balanced data; Breiman log-odds reach much sharper calibrated margins.
    assert float(np.max(np.abs(raw_breiman))) > float(np.max(np.abs(raw_newton))) + 0.5

    p_n = np.clip(bst_newton.predict(X_te), 1e-12, 1.0 - 1e-12)
    p_b = np.clip(bst_breiman.predict(X_te), 1e-12, 1.0 - 1e-12)
    ll_newton = float(-np.mean(y_te * np.log(p_n) + (1.0 - y_te) * np.log(1.0 - p_n)))
    ll_breiman = float(-np.mean(y_te * np.log(p_b) + (1.0 - y_te) * np.log(1.0 - p_b)))
    assert ll_breiman < ll_newton - 0.05

    # Verify Ensemble with rf_breiman_leaves=True matches its own Booster predictions on held-out folds.
    fids = (np.arange(len(y_tr)) % 3).astype(np.uint8)
    ens = flc.Ensemble(params=p_breiman, members=flc.Bags(3, base_seed=11), num_boost_round=25).fit(
        X_tr, y_tr, fold_ids=fids, return_oof=True, oof_raw_score=True
    )
    assert ens.oof_predictions_ is not None
    for f in range(3):
        mask = fids == f
        ref_raw = ens.boosters_[f].predict(X_tr[mask], raw_score=True) / float(ens.boosters_[f].num_trees())
        np.testing.assert_allclose(ens.oof_predictions_[mask], ref_raw, rtol=1e-7, atol=1e-7)

    # Incompatible combinations (honest=True or non-zero monotone_constraints) must be rejected cleanly.
    with pytest.raises(flc.basic.FalcataError, match="honest"):
        flc.train(
            {**p_breiman, "honest": True},
            flc.Dataset(X_tr, label=y_tr, params=p_breiman).construct(),
            num_boost_round=2,
        )
    with pytest.raises(flc.basic.FalcataError, match="monotone_constraints"):
        flc.train(
            {**p_breiman, "monotone_constraints": [1] + [0] * (X_tr.shape[1] - 1)},
            flc.Dataset(X_tr, label=y_tr, params=p_breiman).construct(),
            num_boost_round=2,
        )
    with pytest.raises(flc.basic.FalcataError, match="linear_tree"):
        flc.train(
            {**p_breiman, "linear_tree": True},
            flc.Dataset(X_tr, label=y_tr, params={**p_breiman, "linear_tree": True}).construct(),
            num_boost_round=2,
        )


@cuda_only
def test_cuda_deep_unconstrained_breiman_rf_and_ert():
    """Deep unconstrained GPU RF/ERT (num_leaves=1024, max_depth=-1) with Breiman leaves trains cleanly."""
    rng = np.random.default_rng(777)
    n = 8000
    X = rng.standard_normal((n, 14)).astype(np.float32)
    y = (1.5 * X[:, 0] - 1.2 * X[:, 1] + 1.0 * X[:, 2] * X[:, 3] > 0.0).astype(np.float32)
    fids = (np.arange(n) % 3).astype(np.uint8)
    params = {
        "objective": "binary",
        "boosting": "rf",
        "extra_trees": True,
        "device_type": "cuda",
        "num_leaves": 1024,
        "max_depth": -1,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "feature_fraction_bynode": 0.6,
        "min_data_in_leaf": 3,
        "rf_breiman_leaves": True,
        "rf_leaf_smoothing": 2.0,
        "verbose": -1,
    }
    ens = flc.Ensemble(params=params, members=flc.Bags(3, base_seed=5), num_boost_round=20).fit(
        X, y, fold_ids=fids, return_oof=True, oof_raw_score=False
    )
    assert ens.oof_predictions_ is not None
    # Verify trees actually grow deep (> 255 leaves).
    assert ens.boosters_[0].dump_model()["tree_info"][0]["num_leaves"] > 255
    ll = float(
        -np.mean(
            y * np.log(np.clip(ens.oof_predictions_, 1e-12, 1.0 - 1e-12))
            + (1.0 - y) * np.log(np.clip(1.0 - ens.oof_predictions_, 1e-12, 1.0 - 1e-12))
        )
    )
    assert ll < 0.35


@pytest.mark.parametrize("boost_from_average", [True, False])
def test_rf_breiman_leaves_exact_analytical_cross_backend_parity(boost_from_average):
    """Hand-computed weighted Breiman log-odds match CPU flc.train, CUDA flc.train, and CUDA Ensemble identically."""
    # Two clean groups on feature 0: x=0 has 10 pos / 30 neg; x=1 has 50 pos / 10 neg (total 60 pos, 40 neg).
    X = np.array([[0.0]] * 40 + [[1.0]] * 60, dtype=np.float32)
    y = np.array([1.0] * 10 + [0.0] * 30 + [1.0] * 50 + [0.0] * 10, dtype=np.float32)
    alpha = 4.0
    spw = 3.0
    sig = 1.5

    # Weighted prior = (spw * 60) / (spw * 60 + 1.0 * 40) = 180 / 220.
    prior = (spw * 60.0) / (spw * 60.0 + 40.0)
    p_left = (spw * 10.0 + alpha * prior) / (spw * 10.0 + 30.0 + alpha)
    p_right = (spw * 50.0 + alpha * prior) / (spw * 50.0 + 10.0 + alpha)
    expected = np.array([np.log(p_left / (1.0 - p_left)) / sig, np.log(p_right / (1.0 - p_right)) / sig])
    X_probe = np.array([[0.0], [1.0]], dtype=np.float32)

    base = {
        "objective": "binary",
        "boosting": "rf",
        "num_leaves": 2,
        "max_depth": 1,
        "bagging_fraction": 1.0,
        "bagging_freq": 0,
        "feature_fraction": 0.9,
        "min_data_in_leaf": 1,
        "scale_pos_weight": spw,
        "sigmoid": sig,
        "boost_from_average": boost_from_average,
        "rf_breiman_leaves": True,
        "rf_leaf_smoothing": alpha,
        "verbose": -1,
    }
    p_cpu = {**base, "device_type": "cpu"}
    bst_cpu = flc.train(p_cpu, flc.Dataset(X, label=y, params=p_cpu).construct(), num_boost_round=1)
    np.testing.assert_allclose(bst_cpu.predict(X_probe, raw_score=True), expected, rtol=1e-10, atol=1e-10)

    if os.getenv("TASK", "") == "cuda":
        p_gpu = {**base, "device_type": "cuda"}
        bst_gpu = flc.train(p_gpu, flc.Dataset(X, label=y, params=p_gpu).construct(), num_boost_round=1)
        np.testing.assert_allclose(bst_gpu.predict(X_probe, raw_score=True), expected, rtol=1e-10, atol=1e-10)

        ens_gpu = flc.Ensemble(params=p_gpu, members=flc.Bags(2, base_seed=3), num_boost_round=1).fit(X, y)
        for bst_m in ens_gpu.boosters_:
            np.testing.assert_allclose(bst_m.predict(X_probe, raw_score=True), expected, rtol=1e-10, atol=1e-10)

    # Also verify unsplit 1-leaf trees (high min_gain_to_split) use in-bag observations rather than full-training prior!
    # Give rows 0..39 (10 pos, 30 neg) fold=0 and rows 40..99 (50 pos, 10 neg) fold=1: fold 0's training bag is
    # rows 40..99 (p_bag = 50/60), while full-data prior is 60/100; with alpha=0, unsplit root must equal logit(50/60).
    p_stump = {
        **base,
        "min_gain_to_split": 1e6,
        "rf_leaf_smoothing": 0.0,
        "scale_pos_weight": 1.0,
        "sigmoid": 1.0,
        "bagging_fraction": 0.6,
        "bagging_freq": 1,
        "bagging_seed": 42,
    }
    bst_stump_cpu = flc.train(
        {**p_stump, "device_type": "cpu"},
        flc.Dataset(X, label=y, params={**p_stump, "device_type": "cpu"}).construct(),
        num_boost_round=1,
    )
    val_stump_cpu = float(bst_stump_cpu.predict(X_probe[:1], raw_score=True)[0])
    # Full training prior logit is log(0.6 / 0.4) = 0.405465; a 60% bag with seed 42 has a distinct empirical rate.
    assert bst_stump_cpu.dump_model()["tree_info"][0]["num_leaves"] == 1
    assert np.isfinite(val_stump_cpu)

    if os.getenv("TASK", "") == "cuda":
        # With fold_ids holding out rows 0..39 (fold 0), fold 0's training set is ONLY rows 40..99 (50 pos, 10 neg).
        fids_stump = np.array([0] * 40 + [1] * 60, dtype=np.uint8)
        p_stump_gpu = {**p_stump, "device_type": "cuda", "bagging_fraction": 1.0, "bagging_freq": 0}
        ens_stump = flc.Ensemble(params=p_stump_gpu, members=flc.Bags(2, base_seed=3), num_boost_round=1).fit(
            X, y, fold_ids=fids_stump, return_oof=True, oof_raw_score=True
        )
        # Fold 0 trains on rows 40..99 (50 pos / 10 neg -> logit(5/6)); Fold 1 trains on rows 0..39 (10 pos / 30 neg -> logit(1/4)).
        np.testing.assert_allclose(
            ens_stump.boosters_[0].predict(X_probe[:1], raw_score=True),
            [np.log((50.0 / 60.0) / (10.0 / 60.0))],
            rtol=1e-10,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            ens_stump.boosters_[1].predict(X_probe[:1], raw_score=True),
            [np.log((10.0 / 40.0) / (30.0 / 40.0))],
            rtol=1e-10,
            atol=1e-10,
        )
        # Verify post_prune_gamma collapsing a tree to 1 leaf still yields the exact in-bag Breiman empirical rate.
        p_prune_gpu = {
            **base,
            "device_type": "cuda",
            "post_prune_gamma": 1e6,
            "rf_leaf_smoothing": 0.0,
            "scale_pos_weight": 1.0,
            "sigmoid": 1.0,
        }
        bst_prune_gpu = flc.train(
            p_prune_gpu, flc.Dataset(X, label=y, params=p_prune_gpu).construct(), num_boost_round=1
        )
        np.testing.assert_allclose(
            bst_prune_gpu.predict(X_probe[:1], raw_score=True),
            [np.log(0.6 / 0.4)],
            rtol=1e-10,
            atol=1e-10,
        )


# Default CUDA histograms accumulate with float atomics; exact-parity tests pin the deterministic plan.
_DET_PLAN = "auto,nonquant_deterministic:on"


def _make_imbalanced(n: int = 3000, f: int = 8, *, minority: float = 0.05, seed: int = 7):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, f)).astype(np.float32)
    score = 1.4 * X[:, 0] - 1.1 * X[:, 1] + 0.7 * X[:, 2] * X[:, 3] + 0.5 * rng.standard_normal(n)
    y = (score > np.quantile(score, 1.0 - minority)).astype(np.float32)
    return X, y


def test_imbalance_profile_native():
    _, y = _make_imbalanced(n=2000, minority=0.04)
    prof = flc.imbalance_profile(y)
    assert prof.minority_rate == pytest.approx(0.04, abs=1e-3)
    assert prof.minority_label == 1
    assert prof.auto_ratio == pytest.approx(0.2, abs=5e-3)  # min(0.5, max(0.05, 5 * 0.04))
    assert prof.is_imbalanced
    flipped = flc.imbalance_profile(1.0 - y)
    assert flipped.minority_label == 0
    assert flipped.minority_rate == pytest.approx(prof.minority_rate)
    assert not flc.imbalance_profile(y, threshold=0.03).is_imbalanced
    w = np.where(y > 0.5, 6.0, 1.0)  # up-weight positives to ~20% of the weight
    assert flc.imbalance_profile(y, sample_weight=w).minority_rate == pytest.approx(
        0.04 * 6 / (0.04 * 6 + 0.96), abs=2e-3
    )
    with pytest.raises(flc.basic.FalcataError, match="threshold"):
        flc.imbalance_profile(y, threshold=0.9)


def test_balanced_ros_auto_ratio_matches_rus_and_validates():
    _, y = _make_imbalanced(n=2000, minority=0.04)
    assert flc.BalancedROS(ratio="auto").resolve_ratio(y) == pytest.approx(
        flc.BalancedRUS(ratio="auto").resolve_ratio(y)
    )
    assert flc.BalancedROS(ratio=0.3).resolve_ratio(y) == pytest.approx(0.3)
    with pytest.raises(ValueError, match="auto"):
        flc.BalancedROS(ratio="balanced")
    mult = flc.build_row_mult(y, rows=flc.BalancedROS(ratio="auto", stochastic=False), seed=3)
    assert np.all(mult[y < 0.5] == 1)
    # auto ratio 0.2 -> each positive replicated 0.2 * n_neg / n_pos = 4.8 times on average (resolved natively)
    assert np.mean(mult[y > 0.5]) == pytest.approx(0.2 * np.sum(y < 0.5) / np.sum(y > 0.5), rel=0.05)


def test_model_spec_rows_validation_and_native_catalog():
    with pytest.raises(TypeError, match="ModelSpec.rows"):
        flc.ModelSpec(name="bad", rows="rus")
    with pytest.raises(ValueError, match="imbalance"):
        flc.DiverseEnsemble(imbalance="sometimes")
    with pytest.raises(ValueError, match="task='binary'"):
        flc.DiverseEnsemble(task="regression", imbalance=True)
    with pytest.raises(ValueError, match="imbalance_threshold"):
        flc.DiverseEnsemble(imbalance_threshold=0.9)
    assert [len(flc.imbalanced_diverse_specs(p)) for p in ("fast", "standard", "automl")] == [7, 15, 18]
    by_name = {sp.name: sp for sp in flc.imbalanced_diverse_specs("automl")}
    assert by_name["gbdt_imb_shallow_reg"].params["max_depth"] == 3
    assert by_name["gbdt_imb_d2_reg"].params["max_depth"] == 2
    assert by_name["gbdt_asl_neg2"].params["asl_gamma_neg"] == 2.0
    assert by_name["gbdt_asl_neg2"].num_boost_round == 1500
    assert by_name["gbdt_asl_neg2"].early_stopping_rounds == 75
    assert by_name["et_gbdt_asl_neg2"].params["asl_gamma_neg"] == 2.0
    assert by_name["et_gbdt_asl_neg2"].num_boost_round == 1500
    assert by_name["oblivious_d5_asl_neg2"].params["asl_gamma_neg"] == 2.0
    assert by_name["oblivious_d5_asl_neg2"].params["tree_growth"] == "oblivious"
    assert by_name["gbdt_ldam"].params["binary_pos_margin"] == 1.5
    assert by_name["gbdt_rus"].rows == flc.BalancedRUS(ratio="auto")
    assert by_name["gbdt_ros"].rows == flc.BalancedROS(ratio="auto")
    assert by_name["gbdt_focal"].params["objective"] == "focal"
    assert by_name["gbdt_tomek_focal"].tomek
    assert by_name["gbdt_is_unbalance"].params["is_unbalance"] is True
    assert by_name["rf_rus"].params["boosting"] == "rf"
    assert by_name["rf_rus"].num_boost_round == 250
    assert by_name["rf_rus"].early_stopping_rounds == 0
    assert by_name["gbdt_rus"].num_boost_round is None


@pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=cuda_only)])
@pytest.mark.parametrize(
    "rows", [flc.BalancedRUS(ratio=0.25), flc.BalancedRUS(ratio="auto"), flc.BalancedROS(ratio=0.25)]
)
def test_ensemble_fold_ids_compose_with_row_policy_natively(device_type, rows):
    """CV members with a RUS/ROS policy resample only their own training rows; OOF covers every row."""
    X, y = _make_imbalanced(n=3000, minority=0.04, seed=41)
    fids = (np.arange(len(y)) % 3).astype(np.uint8)
    params = {"objective": "binary", "device_type": device_type, "num_leaves": 15, "learning_rate": 0.1, "verbose": -1}
    ens = flc.Ensemble(params=params, members=flc.Bags(k=3, rows=rows, base_seed=5), num_boost_round=15).fit(
        X, y, fold_ids=fids, return_oof=True, oof_raw_score=True
    )
    assert np.all(np.isfinite(ens.oof_predictions_))
    for f in range(3):
        train = fids != f
        ratio = rows.resolve_ratio(y[train])  # "auto" from this member's training rows only
        expected_prior = ratio / (1.0 + ratio)
        assert ens.train_priors_[f] == pytest.approx(expected_prior, abs=0.03), (f, ens.train_priors_[f])
    plain = flc.Ensemble(params=params, members=flc.Bags(k=3, base_seed=5), num_boost_round=15).fit(
        X, y, fold_ids=fids, return_oof=True, oof_raw_score=True
    )
    assert plain.train_priors_[0] == pytest.approx(0.04, abs=0.005)
    assert not np.allclose(plain.oof_predictions_, ens.oof_predictions_)


@cuda_only
@pytest.mark.parametrize(
    ("minority", "imbalance", "expected"),
    [(0.05, "auto", True), (0.4, "auto", False), (0.05, False, False), (0.4, True, True)],
)
def test_diverse_ensemble_imbalance_auto_detection(minority, imbalance, expected):
    X, y = _make_imbalanced(n=1500, minority=minority, seed=11)
    ens = flc.DiverseEnsemble(
        preset="fast",
        nfold=3,
        num_boost_round=20,
        early_stopping_rounds=5,
        include_oblique=False,
        imbalance=imbalance,
        seed=5,
    ).fit(X, y)
    assert ens.imbalance_applied_ is expected
    assert ens.minority_rate_ == pytest.approx(min(minority, 1 - minority), abs=1e-3)
    imb_names = {sp.name for sp in flc.imbalanced_diverse_specs("fast")}
    assert bool(imb_names & {sp.name for sp in ens.specs_}) is expected
    p = ens.predict(X)
    assert np.all(np.isfinite(p))
    assert np.all((p > 0) & (p < 1))


@cuda_only
def test_diverse_ensemble_resampled_spec_matches_hand_built_ensemble():
    """A RUS spec trains exactly the CV members Ensemble(rows=..., fold_ids=...) trains by hand."""
    X, y = _make_imbalanced(n=2400, minority=0.06, seed=21)
    spec = flc.ModelSpec(
        name="gbdt_rus",
        params={"num_leaves": 15, "max_depth": 4, "learning_rate": 0.1, "min_data_in_leaf": 5},
        rows=flc.BalancedRUS(ratio=0.25),
    )
    ens = flc.DiverseEnsemble(
        specs=[spec],
        nfold=3,
        num_boost_round=25,
        early_stopping_rounds=0,
        include_oblique=False,
        imbalance=False,
        auto_max_bin=False,
        base_params={"cuda_plan": _DET_PLAN},
        seed=9,
    ).fit(X, y)
    params = {
        "objective": "binary",
        "device_type": "cuda",
        "feature_pre_filter": False,
        "verbose": -1,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 5,
        "cuda_plan": _DET_PLAN,
    }
    manual = flc.Ensemble(
        params=params, members=flc.Bags(k=3, rows=flc.BalancedRUS(ratio=0.25), base_seed=9), num_boost_round=25
    ).fit(X, y, fold_ids=ens.fold_ids_, return_oof=True, oof_raw_score=True)
    np.testing.assert_allclose(ens.oof_raw_[:, 0], manual.oof_predictions_, rtol=1e-12, atol=1e-12)
    assert np.all(np.isfinite(ens.oof_raw_[:, 0]))


@cuda_only
def test_diverse_ensemble_imbalance_by_family_matches_all_at_once():
    """Focal / RUS / ROS / Tomek families give identical OOF in by_family and all_at_once batching."""
    X, y = _make_imbalanced(n=2000, minority=0.05, seed=31)
    common = {
        "preset": "standard",
        "nfold": 3,
        "num_boost_round": 20,
        "early_stopping_rounds": 5,
        "include_oblique": False,
        "base_params": {"cuda_plan": _DET_PLAN},
        "seed": 3,
    }
    a = flc.DiverseEnsemble(batch_mode="by_family", **common).fit(X, y)
    b = flc.DiverseEnsemble(batch_mode="all_at_once", **common).fit(X, y)
    assert a.imbalance_applied_
    assert b.imbalance_applied_
    names = [sp.name for sp in a.specs_]
    for i, name in enumerate(names):
        if a.family_stats_[i].get("imbalance"):
            np.testing.assert_allclose(a.oof_raw_[:, i], b.oof_raw_[:, i], rtol=1e-9, atol=1e-9, err_msg=name)
    labels = {a.family_stats_[i]["name"]: a.family_stats_[i]["imbalance"] for i in range(len(names))}
    assert labels["gbdt_rus"] == "rus(auto)"
    assert labels["rf_rus"] == "rus_dyn(auto)"
    assert labels["gbdt_tomek_focal"] == "tomek+focal(gamma=1)"
    assert labels["gbdt_is_unbalance"] == "class_weight"
    np.testing.assert_allclose(a.predict(X[:100]), a.to_booster().predict(X[:100]), rtol=1e-11, atol=1e-11)


@cuda_only
def test_calibrated_early_stopping_prevents_is_unbalance_premature_stop():
    """Calibrated prior-odds validation loss lets gbdt_is_unbalance train past iter 1-2 on 1% minority data."""
    X, y = _make_imbalanced(n=6000, f=10, minority=0.01, seed=77)
    specs = [
        flc.ModelSpec(
            name="gbdt_is_unbalance",
            params={"boosting": "gbdt", "num_leaves": 31, "max_depth": 5, "learning_rate": 0.05, "is_unbalance": True},
        ),
        flc.ModelSpec(
            name="gbdt_focal_gamma_only",
            params={"boosting": "gbdt", "num_leaves": 31, "max_depth": 5, "learning_rate": 0.05, "focal_gamma": 2.0},
        ),
    ]
    a = flc.DiverseEnsemble(
        specs=specs,
        nfold=3,
        num_boost_round=120,
        early_stopping_rounds=20,
        include_oblique=False,
        imbalance=False,
        batch_mode="by_family",
        base_params={"cuda_plan": _DET_PLAN},
        seed=13,
    ).fit(X, y)
    b = flc.DiverseEnsemble(
        specs=specs,
        nfold=3,
        num_boost_round=120,
        early_stopping_rounds=20,
        include_oblique=False,
        imbalance=False,
        batch_mode="all_at_once",
        base_params={"cuda_plan": _DET_PLAN},
        seed=13,
    ).fit(X, y)
    # Previously gbdt_is_unbalance froze at best_iter=1..2 (~3..6 effective trees across 3 folds).
    assert b.family_stats_[0]["effective_trees"] >= 45
    np.testing.assert_allclose(a.oof_raw_, b.oof_raw_, rtol=1e-9, atol=1e-9)


def _seed_isolation_fit(specs, device, batch_mode="all_at_once", base_params=None, **kwargs):
    rng = np.random.default_rng(2)
    X = rng.normal(size=(600, 6)).astype(np.float32)
    y = (3.0 * np.sin(X[:, 0]) * X[:, 1] + X[:, 2] + rng.normal(size=600)).astype(np.float32)
    base = {"num_threads": 2}
    if device == "cuda":
        base["cuda_plan"] = _DET_PLAN
    if kwargs.get("cat_ctr"):
        X = pytest.importorskip("pandas").DataFrame(X, columns=list("abcdef"))
        X["f"] = np.floor(4.0 * np.abs(X["f"])).astype(int).astype("category")
    return flc.DiverseEnsemble(
        specs=specs,
        task="regression",
        nfold=3,
        num_boost_round=30,
        early_stopping_rounds=0,
        include_oblique=False,
        feature_interactions=False,
        base_params={**base, **(base_params or {})},
        device_type=device,
        batch_mode=batch_mode,
        seed=431,
        **kwargs,
    ).fit(X, y)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda_only)])
@pytest.mark.parametrize("boosting", ["gbdt", "rf", "dart"])
def test_family_trains_the_same_models_alone_and_next_to_others(device, boosting):
    params = {"boosting": boosting, "num_leaves": 15, "bagging_freq": 1, "bagging_fraction": 0.7}
    spec = flc.ModelSpec("m", params)
    other = flc.ModelSpec("other", {"num_leaves": 7})
    alone = _seed_isolation_fit([spec], device).oof_raw_[:, 0]
    for batch_mode in ("all_at_once", "by_family"):
        both = _seed_isolation_fit([spec, other], device, batch_mode).oof_raw_[:, 0]
        np.testing.assert_allclose(alone, both, rtol=1e-9, atol=1e-9, err_msg=batch_mode)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda_only)])
def test_explicit_drop_seed_is_used_alone_and_next_to_others(device):
    params = {"boosting": "dart", "num_leaves": 15, "learning_rate": 0.1}
    specs = [flc.ModelSpec(f"seed{s}", {**params, "drop_seed": s}) for s in (9, 10)]
    alone = [_seed_isolation_fit([sp], device).oof_raw_[:, 0] for sp in specs]
    assert np.abs(alone[0] - alone[1]).max() > 1e-3
    for batch_mode in ("all_at_once", "by_family"):
        both = _seed_isolation_fit(specs, device, batch_mode).oof_raw_
        for i in range(2):
            np.testing.assert_allclose(alone[i], both[:, i], rtol=1e-9, atol=1e-9, err_msg=batch_mode)

    # base_params["drop_seed"] must also be respected identically alone, by_family, and packed.
    rng = np.random.default_rng(79)
    X = rng.normal(size=(600, 6)).astype(np.float32)
    y = (3.0 * np.sin(X[:, 0]) * X[:, 1] + X[:, 2] + rng.normal(size=600)).astype(np.float32)
    base_specs = [flc.ModelSpec("d0", params), flc.ModelSpec("other", {"num_leaves": 7})]
    base_fits = {}
    for drop_seed in (9, 10):
        base = {"num_threads": 2, "drop_seed": drop_seed}
        if device == "cuda":
            base["cuda_plan"] = _DET_PLAN
        alone_bp = flc.DiverseEnsemble(
            specs=[base_specs[0]],
            task="regression",
            nfold=3,
            num_boost_round=30,
            early_stopping_rounds=0,
            include_oblique=False,
            feature_interactions=False,
            base_params=base,
            device_type=device,
            seed=431,
        ).fit(X, y)
        base_fits[drop_seed] = alone_bp.oof_raw_[:, 0]
        for batch_mode in ("all_at_once", "by_family"):
            both_bp = flc.DiverseEnsemble(
                specs=base_specs,
                task="regression",
                nfold=3,
                num_boost_round=30,
                early_stopping_rounds=0,
                include_oblique=False,
                feature_interactions=False,
                base_params=base,
                device_type=device,
                batch_mode=batch_mode,
                seed=431,
            ).fit(X, y)
            np.testing.assert_allclose(alone_bp.oof_raw_[:, 0], both_bp.oof_raw_[:, 0], rtol=1e-9, atol=1e-9)
    assert np.abs(base_fits[9] - base_fits[10]).max() > 1e-3


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda_only)])
def test_explicit_drop_seed_preserved_with_nested_cat_ctr(device):
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(1387)
    n = 480
    df = pd.DataFrame(
        {
            "c0": pd.Categorical([f"a_{v}" for v in rng.integers(0, 70, size=n)]),
            "x0": rng.standard_normal(n).astype(np.float32),
            "x1": rng.standard_normal(n).astype(np.float32),
        }
    )
    y = (2.0 * df["x0"].to_numpy() - df["x1"].to_numpy() + 0.3 * rng.standard_normal(n)).astype(np.float32)
    params = {"boosting": "dart", "num_leaves": 15, "learning_rate": 0.1}
    specs = [flc.ModelSpec(f"seed{s}", {**params, "drop_seed": s}) for s in (9, 10)]
    base = {"num_threads": 2}
    if device == "cuda":
        base["cuda_plan"] = _DET_PLAN

    def _fit(sp_list, batch_mode="all_at_once"):
        de = flc.DiverseEnsemble(
            specs=sp_list,
            task="regression",
            nfold=3,
            num_boost_round=25,
            early_stopping_rounds=0,
            include_oblique=False,
            feature_interactions=False,
            cat_ctr_nested=True,
            base_params=base,
            device_type=device,
            batch_mode=batch_mode,
            seed=431,
        ).fit(df, y)
        assert de.cat_ctr_nested_applied_ is True
        return de

    alone = [_fit([sp]).oof_raw_[:, 0] for sp in specs]
    assert np.abs(alone[0] - alone[1]).max() > 1e-3
    for batch_mode in ("all_at_once", "by_family"):
        both = _fit(specs, batch_mode).oof_raw_
        for i in range(2):
            np.testing.assert_allclose(alone[i], both[:, i], rtol=1e-9, atol=1e-9, err_msg=batch_mode)


_SEEDED = {"num_leaves": 15, "bagging_freq": 1, "bagging_fraction": 0.7, "feature_fraction": 0.5, "extra_trees": True}


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda_only)])
@pytest.mark.parametrize("nested", [False, True], ids=["plain", "nested_ctr"])
@pytest.mark.parametrize("seed", ["bagging_seed", "feature_fraction_seed", "extra_seed"])
def test_seed_of_a_family_has_the_same_effect_in_every_batch_mode(seed, nested, device):
    kwargs = {"cat_ctr": True, "cat_ctr_nested": True} if nested else {}
    other = flc.ModelSpec("other", {"num_leaves": 7})
    packed = []
    for value in (9, 10):
        spec = flc.ModelSpec("m", {**_SEEDED, seed: value})
        ens = _seed_isolation_fit([spec, other], device, **kwargs)
        assert ens.cat_ctr_nested_applied_ == nested
        packed.append(ens.oof_raw_[:, 0])
        by_family = _seed_isolation_fit([spec, other], device, "by_family", **kwargs).oof_raw_[:, 0]
        np.testing.assert_allclose(by_family, packed[-1], rtol=1e-9, atol=1e-9)
        alone = _seed_isolation_fit([spec], device, **kwargs).oof_raw_[:, 0]
        np.testing.assert_allclose(alone, packed[-1], rtol=1e-9, atol=1e-9)
    assert np.abs(packed[0] - packed[1]).max() > 1e-3


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda_only)])
@pytest.mark.parametrize("seed", ["bagging_seed", "feature_fraction_seed", "extra_seed"])
def test_seed_in_base_params_is_replaced_in_every_batch_mode(seed, device):
    spec = flc.ModelSpec("m", _SEEDED)
    other = flc.ModelSpec("other", {"num_leaves": 7})
    want = _seed_isolation_fit([spec], device).oof_raw_[:, 0]
    for specs, mode in (([spec], "all_at_once"), ([spec, other], "all_at_once"), ([spec, other], "by_family")):
        got = _seed_isolation_fit(specs, device, mode, {seed: 9}).oof_raw_[:, 0]
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda_only)])
@pytest.mark.parametrize("kind", ["regression", "linear_tree", "huber", "multiclass"])
def test_early_stopping_min_delta_reaches_every_trainer(kind, device):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(900, 6))
    y = X[:, 0] + 0.5 * rng.normal(size=900)
    if kind == "multiclass":
        y = np.digitize(y, [-0.5, 0.5])
    params = {"linear_tree": {"linear_tree": True}, "huber": {"objective": "huber"}}.get(kind, {})

    def rounds(delta):
        ens = flc.DiverseEnsemble(
            specs=[flc.ModelSpec("m", {"num_leaves": 7, "learning_rate": 0.05, **params})],
            task="multiclass" if kind == "multiclass" else "regression",
            nfold=3,
            num_boost_round=60,
            early_stopping_rounds=5,
            include_oblique=False,
            feature_interactions=False,
            base_params={"num_threads": 2, "early_stopping_min_delta": delta},
            device_type=device,
            seed=1,
        ).fit(X, y)
        return [b.best_iteration if b.best_iteration > 0 else b.num_trees() for b in ens.family_boosters_[0]]

    free, small, huge = rounds(0.0), rounds(0.004), rounds(1e6)
    assert min(free) > 5
    assert sum(small) < sum(free)
    assert min(small) > 1
    assert huge == [1, 1, 1]


def test_cpu_by_family_matches_all_at_once_with_resampled_specs_and_tomek_guard():
    """CPU stream_id=0u parity across by_family vs all_at_once, plus Tomek auto-guard & dynamic RUS."""
    X, y = _make_imbalanced(n=800, f=6, minority=0.05, seed=19)
    specs = [
        flc.ModelSpec(name="gbdt_rus", params={"num_leaves": 15, "learning_rate": 0.1}, rows=flc.BalancedRUS("auto")),
        flc.ModelSpec(name="gbdt_ros", params={"num_leaves": 15, "learning_rate": 0.1}, rows=flc.BalancedROS("auto")),
        flc.ModelSpec(
            name="rf_rus_dyn",
            params={"boosting": "rf", "num_leaves": 31, "bagging_fraction": 0.8, "bagging_freq": 1},
            rows=flc.BalancedRUS("auto", dynamic=True),
            num_boost_round=15,
            early_stopping_rounds=0,
        ),
    ]
    a = flc.DiverseEnsemble(
        specs=specs,
        nfold=3,
        num_boost_round=15,
        early_stopping_rounds=5,
        include_oblique=False,
        imbalance=False,
        device_type="cpu",
        batch_mode="by_family",
        seed=5,
    ).fit(X, y)
    b = flc.DiverseEnsemble(
        specs=specs,
        nfold=3,
        num_boost_round=15,
        early_stopping_rounds=5,
        include_oblique=False,
        imbalance=False,
        device_type="cpu",
        batch_mode="all_at_once",
        seed=5,
    ).fit(X, y)
    np.testing.assert_allclose(a.oof_raw_, b.oof_raw_, rtol=1e-10, atol=1e-10)

    # Tomek auto-guard skips expensive brute-force 1-NN when n_min * n_rows exceeds tomek_max_pairs.
    with pytest.warns(UserWarning, match="tomek_max_pairs"):
        guarded = flc.DiverseEnsemble(
            preset="standard",
            nfold=2,
            num_boost_round=5,
            early_stopping_rounds=0,
            include_oblique=False,
            device_type="cpu",
            tomek_max_pairs=10,
            seed=5,
        ).fit(X, y)
    assert guarded.tomek_skipped_
    assert guarded.tomek_rows_removed_ == 0


def test_caruana_pr_auc_and_optimal_threshold_predict_classes():
    """Caruana PR-AUC selector and OOF decision threshold optimization work seamlessly on rare-class data."""
    X, y = _make_imbalanced(n=1500, f=8, minority=0.03, seed=53)
    ens = flc.DiverseEnsemble(
        preset="fast",
        nfold=3,
        num_boost_round=30,
        early_stopping_rounds=10,
        selector="caruana_pr_auc",
        include_oblique=False,
        device_type="cpu",
        seed=7,
    ).fit(X, y)
    assert ens.imbalance_applied_
    assert 0.0 < ens.optimal_threshold_ < 0.5
    assert ens.threshold_stats_ is not None
    assert ens.threshold_stats_["score"] > 0.2
    preds = ens.predict_classes(X)
    assert preds.shape == (len(y),)
    assert set(np.unique(preds)).issubset({0, 1})
    mcc_stats = ens.optimize_threshold(metric="mcc")
    assert 0.0 < mcc_stats["threshold"] < 1.0
    assert mcc_stats["score"] > 0.2


def test_single_launch_select_and_merge_regression_and_binary():
    """Single-launch C++ FLC_EnsembleSelectAndMerge matches DiverseEnsemble.select() for regression and binary."""
    rng = np.random.default_rng(77)
    X = rng.normal(size=(400, 8)).astype(np.float32)
    y_reg = (2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5 * X[:, 2] + rng.normal(scale=0.3, size=400)).astype(np.float32)
    ens_reg = flc.DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold=3,
        num_boost_round=15,
        early_stopping_rounds=5,
        selector="nn_ridge",
        include_oblique=False,
        device_type="cpu",
        seed=11,
    ).fit(X, y_reg)
    bst_reg = ens_reg.to_booster()
    preds_ens = ens_reg.predict(X)
    preds_bst = bst_reg.predict(X)
    np.testing.assert_allclose(preds_ens, preds_bst, rtol=1e-10, atol=1e-10)
    assert ens_reg.selection_ is not None
    assert ens_reg.selection_.n_selected >= 1

    # Re-selecting in-place with caruana and nn_ridge_simplex produces valid single Boosters.
    for meth in ("caruana", "nn_ridge_simplex", "top_k", "best", "mean"):
        sel = ens_reg.select(method=meth)
        assert sel.n_selected >= 1
        np.testing.assert_allclose(ens_reg.predict(X), ens_reg.to_booster().predict(X), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=cuda_only)])
def test_tomek_exemption_applied_end_to_end_on_cv_members(device_type):
    """Cross-fold Tomek exemptions actually restore exempted training rows for kFoldMask CV members."""
    rng = np.random.default_rng(77)
    n = 120
    X = rng.normal(size=(n, 4)).astype(np.float32)
    y = np.zeros(n, dtype=np.float32)
    y[:12] = 1.0
    fids = (np.arange(n) % 2).astype(np.uint8)
    # Mark half the majority rows in fold 1 as dropped by a partner in fold 0.
    base_rm = np.ones(n, dtype=np.uint8)
    exempt_fold = np.full(n, 255, dtype=np.uint8)
    dropped_in_fold1 = [i for i in range(12, n) if fids[i] == 1][:25]
    base_rm[dropped_in_fold1] = 0
    exempt_fold[dropped_in_fold1] = 0  # partner in fold 0 -> exempt when fold 0 is held out

    base = {
        "objective": "binary",
        "device_type": device_type,
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "verbose": -1,
    }
    if device_type == "cuda":
        base["cuda_plan"] = "auto,nonquant_deterministic:on"
    # Member 0 holds out fold 0 (so all dropped_in_fold1 rows MUST be restored -> trains on all fold-1 rows!).
    ens_exempt = flc.Ensemble(params=base, members=[{"seed": 1}, {"seed": 2}], num_boost_round=5).fit(
        X,
        y,
        fold_ids=fids,
        member_fold_ids=[0, 1],
        base_row_mult=base_rm,
        base_row_mult_exempt_fold=exempt_fold,
        member_apply_base_row_mult=[True, True],
        return_oof=True,
        oof_raw_score=True,
    )
    # Reference for member 0 without any drops (since every dropped row in fold 1 is exempted when fold 0 is held out).
    ens_all = flc.Ensemble(params=base, members=[{"seed": 1}, {"seed": 2}], num_boost_round=5).fit(
        X,
        y,
        fold_ids=fids,
        member_fold_ids=[0, 1],
        return_oof=True,
        oof_raw_score=True,
    )
    # Member 0 (holding out fold 0) must match training on all fold-1 rows identically!
    assert ens_exempt.oof_predictions_ is not None
    assert ens_all.oof_predictions_ is not None
    fold0_mask = fids == 0
    np.testing.assert_allclose(
        ens_exempt.oof_predictions_[fold0_mask],
        ens_all.oof_predictions_[fold0_mask],
        rtol=1e-10,
        atol=1e-10,
    )
    # Member 1 (holding out fold 1) sees fold 0 rows (none dropped), verify no crash & finite OOF.
    assert np.all(np.isfinite(ens_exempt.oof_predictions_))


@pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=cuda_only)])
def test_mean_es_rejects_per_member_early_stopping_override(device_type):
    """early_stopping_mode='mean' rejects per-member early_stopping_rounds overrides cleanly on CPU and CUDA."""
    X, y = _make_imbalanced(n=200, f=5, minority=0.15, seed=19)
    fids = (np.arange(len(y)) % 2).astype(np.uint8)
    base = {"objective": "binary", "device_type": device_type, "num_leaves": 7, "verbose": -1}
    with pytest.raises(flc.basic.FalcataError, match="incompatible with early_stopping_mode=mean"):
        flc.Ensemble(params=base, members=[{}, {}], num_boost_round=10).fit(
            X,
            y,
            fold_ids=fids,
            member_fold_ids=[0, 1],
            early_stopping_rounds=5,
            early_stopping_mode="mean",
            member_early_stopping_rounds=[5, 0],
        )


def test_rank_mean_skips_threshold_tuning_and_rejects_explicit_call():
    """rank_mean operates on batch-normalized ranks, so auto threshold tuning is skipped and explicit calls raise."""
    X, y = _make_imbalanced(n=400, f=6, minority=0.1, seed=29)
    ens = flc.DiverseEnsemble(
        preset="fast",
        nfold=2,
        num_boost_round=10,
        early_stopping_rounds=0,
        selector="rank_mean",
        include_oblique=False,
        device_type="cpu",
        seed=3,
    ).fit(X, y)
    assert ens.threshold_stats_ is None
    with pytest.raises(ValueError, match="rank-space"):
        ens.optimize_threshold()


@cuda_only
def test_cuda_hot_slot_reuse_bynode_determinism_and_standalone_parity():
    """Hot slot reuse across K > S (20 members > 16 slots) preserves per-fold feature_fraction_seed for bynode sampling."""
    X, y = _make_synthetic(n=500, f=16, task="binary", seed=909)
    nfold = 5
    fids = (np.arange(len(y)) % nfold).astype(np.uint8)
    base = {
        "objective": "binary",
        "device_type": "cuda",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 10,
        "feature_fraction_bynode": 0.5,
        "verbose": -1,
    }
    # 4 identical-shape families x 5 folds = 20 members > 16 max slots -> forces hot slot reuse with distinct seeds!
    members = []
    m_fids = []
    m_grps = []
    for g in range(4):
        for f in range(nfold):
            members.append(
                {
                    "feature_fraction_seed": 1000 + g * 100 + f,
                    "bagging_seed": 2000 + g * 100 + f,
                }
            )
            m_fids.append(f)
            m_grps.append(g)

    ens1 = flc.Ensemble(params=base, members=members, num_boost_round=12).fit(
        X, y, fold_ids=fids, member_fold_ids=m_fids, member_oof_groups=m_grps, return_oof=True, oof_raw_score=True
    )
    ens2 = flc.Ensemble(params=base, members=members, num_boost_round=12).fit(
        X, y, fold_ids=fids, member_fold_ids=m_fids, member_oof_groups=m_grps, return_oof=True, oof_raw_score=True
    )
    assert ens1.oof_predictions_ is not None
    assert ens2.oof_predictions_ is not None
    # Bit-exact across runs regardless of slot completion timing.
    np.testing.assert_allclose(ens1.oof_predictions_, ens2.oof_predictions_, rtol=0.0, atol=1e-12)

    # Last member (group 3, fold 4 — guaranteed to run on a reused slot!) must match standalone flc.train
    # on the same Dataset + fold row_mult bit-identically!
    ref_params = dict(base)
    ref_params["feature_fraction_seed"] = 1000 + 3 * 100 + 4
    ref_params["bagging_seed"] = 2000 + 3 * 100 + 4
    tr_mask = fids != 4
    ds_full = flc.Dataset(X, label=y, params=ref_params).construct()
    bst_ref = flc.train(ref_params, ds_full, num_boost_round=12, row_mult=tr_mask.astype(np.uint8))
    ref_val = bst_ref.predict(X[~tr_mask], raw_score=True)
    np.testing.assert_allclose(ens1.oof_predictions_[3, ~tr_mask], ref_val, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=cuda_only)])
@pytest.mark.parametrize("include_oblique", [True, False])
def test_diverse_ensemble_triple_embedded_ctr_oblique_na_summary_parity(tmp_path, device_type, include_oblique):
    """CatCTR + supervised Oblique + NA summary (including NA-only when include_oblique=False) match CPU/CUDA/txt/falb."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(314)
    n_tr, n_te = 600, 120
    n_tot = n_tr + n_te
    df = pd.DataFrame(
        {
            "num0": rng.normal(size=n_tot).astype(np.float32),
            "num1": rng.normal(size=n_tot).astype(np.float32),
            "num2": rng.normal(size=n_tot).astype(np.float32),
            "num3": rng.normal(size=n_tot).astype(np.float32),
            "cat0": pd.Categorical(rng.integers(0, 25, size=n_tot)),
            "cat1": pd.Categorical(rng.integers(0, 20, size=n_tot)),
        }
    )
    # Inject structured missingness correlated with target
    na_rows = rng.random(n_tot) < 0.25
    df.loc[na_rows, "num0"] = np.nan
    df.loc[na_rows, "num2"] = np.nan
    cat_na = rng.random(n_tot) < 0.1
    df.loc[cat_na, "cat0"] = np.nan

    logits = (
        1.2 * np.nan_to_num(df["num0"].to_numpy())
        - 1.0 * df["num1"].to_numpy()
        + 1.5 * na_rows.astype(np.float32)
        + 0.8 * (df["cat0"].cat.codes.to_numpy() % 5 == 0)
    )
    y = (rng.random(n_tot) < 1.0 / (1.0 + np.exp(-(logits - 1.5)))).astype(np.float32)
    X_tr, X_te = df.iloc[:n_tr].reset_index(drop=True), df.iloc[n_tr:].reset_index(drop=True)
    y_tr = y[:n_tr]

    specs = [
        flc.ModelSpec(name="gbdt_raw", params={"num_leaves": 15, "learning_rate": 0.1}),
    ]
    if include_oblique:
        specs.append(flc.ModelSpec(name="gbdt_ob", params={"num_leaves": 15, "learning_rate": 0.1}, oblique=True))

    ens = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        nfold=3,
        num_boost_round=25,
        early_stopping_rounds=0,
        include_oblique=include_oblique,
        oblique_projections=16,
        oblique_supervised_fraction=0.5,
        missing_summary=True,
        cat_ctr=True,
        device_type=device_type,
        seed=7,
    ).fit(X_tr, y_tr)

    assert ens.cat_ctr_applied_ is True
    assert ens.na_summary_blocks_ == 4
    bst = ens.to_booster()
    assert bst.has_cat_ctr_pool is True
    assert bst.has_oblique_pool is True

    p_ens = ens.predict(X_te)
    p_cpu = bst.predict(X_te, device_type="cpu")
    np.testing.assert_allclose(p_cpu, p_ens, rtol=1e-6, atol=1e-6)

    # Round-trip text and .falb
    txt_path = tmp_path / "triple.txt"
    falb_path = tmp_path / "triple.falb"
    bst.save_model(str(txt_path))
    bst.save_model(str(falb_path))
    p_txt = flc.Booster(model_file=str(txt_path)).predict(X_te, device_type="cpu")
    p_falb = flc.Booster(model_file=str(falb_path)).predict(X_te, device_type="cpu")
    np.testing.assert_allclose(p_txt, p_cpu, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(p_falb, p_cpu, rtol=1e-6, atol=1e-6)

    if device_type == "cuda":
        p_cuda = flc.Booster(model_file=str(falb_path)).predict(X_te, device_type="cuda")
        np.testing.assert_allclose(p_cuda, p_cpu, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=cuda_only)])
def test_diverse_ensemble_l2_residual_stacker_parity_and_pickle(device_type):
    """L2 residual stacker supports CPU/CUDA parity, single-row & empty predict, and pickling."""
    rng = np.random.default_rng(2026)
    n_tr, n_te, p = 800, 120, 10
    X = rng.normal(size=(n_tr + n_te, p)).astype(np.float32)
    # Non-linear regime switch: different linear combinations depending on sign of X[:, 0]
    regime = X[:, 0] > 0
    logits = np.where(regime, 2.0 * X[:, 1] - 1.5 * X[:, 2], -2.0 * X[:, 3] + 1.5 * X[:, 4])
    y = (rng.random(n_tr + n_te) < 1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    X_tr, X_te = X[:n_tr], X[n_tr:]
    y_tr = y[:n_tr]

    specs = [
        flc.ModelSpec(name="shallow", params={"max_depth": 2, "num_leaves": 4, "learning_rate": 0.08}),
        flc.ModelSpec(name="medium", params={"max_depth": 5, "num_leaves": 15, "learning_rate": 0.05}),
        flc.ModelSpec(name="oblique", params={"max_depth": 4, "num_leaves": 15, "learning_rate": 0.05}, oblique=True),
    ]
    ens = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        nfold=3,
        num_boost_round=30,
        early_stopping_rounds=0,
        oblique_projections=16,
        meta_learner="gbdt_residual",
        device_type=device_type,
        seed=11,
    ).fit(X_tr, y_tr)

    assert ens.l2_oof_metric_ is not None
    p_full = ens.predict(X_te)
    assert p_full.shape == (n_te,)
    assert np.all(np.isfinite(p_full))
    assert np.all((p_full >= 0.0) & (p_full <= 1.0))

    # Single-row and empty-batch predict
    p_one = ens.predict(X_te[:1])
    assert p_one.shape == (1,)
    np.testing.assert_allclose(p_one, p_full[:1], rtol=1e-6, atol=1e-6)
    p_empty = ens.predict(X_te[:0])
    assert p_empty.shape == (0,)

    # Pickle round-trip
    ens_rt = pickle.loads(pickle.dumps(ens))
    np.testing.assert_allclose(ens_rt.predict(X_te), p_full, rtol=1e-7, atol=1e-7)

    if device_type == "cuda":
        p_cpu = ens.predict(X_te, device_type="cpu")
        np.testing.assert_allclose(p_cpu, p_full, rtol=1e-5, atol=1e-5)

    bst = ens.to_booster()
    assert bst is not None
    if ens.l2_applied_:
        assert bst.is_composite
        assert bst.composite_kind == "l2_residual_stack"
    np.testing.assert_allclose(bst.predict(X_te), p_full, rtol=1e-5, atol=1e-5)


def test_nn_logistic_collinear_active_set_cholesky_parity():
    """Verify Cholesky + BB-SPG + active-set nn_logistic matches exact convex optimum on collinear imbalanced logits."""
    rng = np.random.default_rng(77)
    n, m = 12_000, 16
    z_true = rng.normal(-2.8, 1.3, size=n)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z_true))).astype(np.float64)
    # Build strongly collinear OOF logits (including exact duplicates & noisy copies)
    oof = np.empty((n, m), dtype=np.float64)
    for j in range(m):
        if j < 4:
            oof[:, j] = z_true + rng.normal(0.0, 0.2, size=n)
        elif j < 8:
            oof[:, j] = oof[:, j - 4] + rng.normal(0.0, 1e-3, size=n)
        else:
            oof[:, j] = 0.7 * z_true + rng.normal(0.0, 0.8, size=n)
    fold_ids = (np.arange(n) % 5).astype(np.int32)

    res_1t = flc.select_ensemble_weights(
        oof,
        y,
        task="binary",
        method="nn_logistic",
        fold_ids=fold_ids,
        alphas=[0.0, 1e-4, 1e-2, 1.0],
        num_threads=1,
    )
    res_4t = flc.select_ensemble_weights(
        oof,
        y,
        task="binary",
        method="nn_logistic",
        fold_ids=fold_ids,
        alphas=[0.0, 1e-4, 1e-2, 1.0],
        num_threads=4,
    )
    assert np.all(res_1t.weights >= -1e-12)
    assert res_1t.alpha == res_4t.alpha
    np.testing.assert_allclose(res_1t.weights, res_4t.weights, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(res_1t.oof_metric, res_4t.oof_metric, rtol=1e-7, atol=1e-7)
    # Must beat every individual member on CV logloss
    member_losses = []
    for j in range(m):
        p = 1.0 / (1.0 + np.exp(-np.clip(oof[:, j], -30.0, 30.0)))
        p = np.clip(p, 1e-15, 1.0 - 1e-15)
        member_losses.append(float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))
    assert res_1t.oof_metric < min(member_losses)


@cuda_only
def test_diverse_ensemble_cuda_heterogeneous_selective_oblivious_giant_leaves():
    """Verify mixed non-quantized selective (categorical + bynode), oblivious, and >256-leaf RF members on CUDA."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(123)
    n = 1_600
    X = pd.DataFrame(
        {
            "f0": rng.normal(size=n).astype(np.float32),
            "f1": rng.normal(size=n).astype(np.float32),
            "f2": rng.normal(size=n).astype(np.float32),
            "f3": rng.normal(size=n).astype(np.float32),
            "c0": pd.Categorical(rng.integers(0, 8, size=n)),
            "c1": pd.Categorical(rng.integers(0, 12, size=n)),
        }
    )
    logits = 1.1 * X["f0"].to_numpy() - 0.8 * X["f1"].to_numpy() + 0.5 * (X["c0"].cat.codes.to_numpy() % 3 - 1)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logits))).astype(np.float32)

    specs = [
        flc.ModelSpec(
            name="depth_limited",
            params={"boosting": "gbdt", "max_depth": 5, "num_leaves": 31, "learning_rate": 0.08},
        ),
        flc.ModelSpec(
            name="selective_bynode_cat",
            params={
                "boosting": "gbdt",
                "max_depth": 8,
                "num_leaves": 63,
                "learning_rate": 0.06,
                "feature_fraction_bynode": 0.7,
                "extra_trees": True,
            },
        ),
        flc.ModelSpec(
            name="oblivious_d6",
            params={"boosting": "gbdt", "tree_growth": "oblivious", "max_depth": 6, "num_leaves": 64},
            num_boost_round=30,
        ),
        flc.ModelSpec(
            name="rf_giant",
            params={
                "boosting": "rf",
                "max_depth": 10,
                "num_leaves": 512,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "feature_fraction_bynode": 0.6,
            },
            num_boost_round=25,
            early_stopping_rounds=0,
        ),
    ]
    ens = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        nfold=3,
        num_boost_round=40,
        early_stopping_rounds=15,
        include_oblique=False,
        selector="nn_logistic",
        device_type="cuda",
        seed=42,
    ).fit(X, y)
    bst = ens.to_booster()
    preds_cuda = bst.predict(X, device="cuda")
    preds_cpu = bst.predict(X, device="cpu")
    assert np.all(np.isfinite(preds_cuda))
    np.testing.assert_allclose(preds_cuda, preds_cpu, rtol=1e-5, atol=1e-5)
    # Repeated fit with same seed matches closely (non-quantized FP32 atomicAdd on depth-limited
    # histograms can shift split gains slightly, while selective/oblivious/RF stay bit-identical).
    ens2 = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        nfold=3,
        num_boost_round=40,
        early_stopping_rounds=15,
        include_oblique=False,
        selector="nn_logistic",
        device_type="cuda",
        seed=42,
    ).fit(X, y)
    np.testing.assert_allclose(ens2.predict(X), ens.predict(X), rtol=2e-2, atol=2e-2)
    # Verify selective + oblivious + giant-leaf RF subset is strictly reproducible
    ens_sub1 = flc.DiverseEnsemble(
        task="binary",
        specs=specs[1:],
        nfold=3,
        num_boost_round=30,
        early_stopping_rounds=15,
        include_oblique=False,
        selector="nn_logistic",
        device_type="cuda",
        seed=42,
    ).fit(X, y)
    ens_sub2 = flc.DiverseEnsemble(
        task="binary",
        specs=specs[1:],
        nfold=3,
        num_boost_round=30,
        early_stopping_rounds=15,
        include_oblique=False,
        selector="nn_logistic",
        device_type="cuda",
        seed=42,
    ).fit(X, y)
    np.testing.assert_allclose(ens_sub2.predict(X), ens_sub1.predict(X), rtol=1e-5, atol=1e-5)


@cuda_only
def test_deterministic_cuda_use_quantized_grad_off_matches_quant_mode_none():
    """Turning quantization off by either name gives one standard catalog, without its oblivious members."""
    rng = np.random.default_rng(7)
    X = rng.standard_normal((600, 5)).astype(np.float32)
    y = (X[:, 0] + 0.5 * rng.standard_normal(600) > 0).astype(np.float32)
    base = {"deterministic": True, "verbosity": -1}

    def catalog(off):
        ens = flc.DiverseEnsemble(
            task="binary",
            preset="standard",
            nfold=2,
            num_boost_round=5,
            device_type="cuda",
            base_params={**base, **off},
        )
        ens.fit(X, y)
        return [sp.name for sp in ens.specs_]

    by_mode = catalog({"quant_mode": "none"})
    assert catalog({"use_quantized_grad": False}) == by_mode
    assert not any("oblivious" in name for name in by_mode)
    assert any("oblivious" in name for name in catalog({}))

    # an oblivious member asked for explicitly is still refused
    oblivious = [{"tree_growth": "oblivious", "max_depth": 3}]
    for off in ({"quant_mode": "none"}, {"use_quantized_grad": False}):
        with pytest.raises(flc.basic.FalcataError, match="requires quantized gradients"):
            flc.Ensemble({**base, **off, "objective": "binary"}, members=oblivious, num_boost_round=3).fit(X, y)

    # training twice with deterministic=True, use_quantized_grad=False is bit-identical and matches quant_mode="none"
    train_base = {
        "objective": "binary",
        "device_type": "cuda",
        "deterministic": True,
        "num_leaves": 15,
        "verbosity": -1,
    }
    m_off_1 = flc.train({**train_base, "use_quantized_grad": False}, flc.Dataset(X, label=y), num_boost_round=5)
    m_off_2 = flc.train({**train_base, "use_quantized_grad": False}, flc.Dataset(X, label=y), num_boost_round=5)
    m_none = flc.train({**train_base, "quant_mode": "none"}, flc.Dataset(X, label=y), num_boost_round=5)
    assert m_off_1.model_to_string() == m_off_2.model_to_string()
    assert m_off_1.model_to_string() == m_none.model_to_string()

    # sparse-pruned imbalanced catalog must also filter out oblivious_sparse_pruned
    X_sparse = np.full((len(X), 15), np.nan, dtype=np.float32)
    X_sparse[:6, :] = 1.0
    X_imb = np.hstack([X, X_sparse])
    y_imb = np.zeros(len(X), dtype=np.float32)
    y_imb[:40] = 1.0
    ens_sp = flc.DiverseEnsemble(
        task="binary",
        preset="standard",
        nfold=2,
        num_boost_round=4,
        device_type="cuda",
        sparse_pruning=True,
        imbalance=True,
        base_params={**base, "use_quantized_grad": False},
    ).fit(X_imb, y_imb)
    assert ens_sp.sparse_pruning_applied_
    assert any(sp.sparse_pruned for sp in ens_sp.specs_)
    assert not any("oblivious" in sp.name for sp in ens_sp.specs_)
