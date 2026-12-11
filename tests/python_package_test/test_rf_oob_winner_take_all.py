"""Tests for Random Forest OOB evaluation, OOB permutation importance, and rf_winner_take_all."""

import os

import numpy as np
import pytest

import falcata as flc

cuda_only = pytest.mark.skipif(
    os.getenv("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _make_regression_data(n=1500, seed=11):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 6)).astype(np.float32)
    y = (2.5 * X[:, 0] - 1.8 * X[:, 1] + 0.4 * rng.standard_normal(n)).astype(np.float32)
    return X, y


def _make_binary_data(n=1500, seed=19):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 6)).astype(np.float32)
    logits = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5 * rng.standard_normal(n)
    y = (logits > 0.0).astype(np.float32)
    return X, y


def _make_multiclass_data(n=1800, num_class=4, seed=29):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 6)).astype(np.float32)
    W = np.array(
        [
            [2.0, -1.5, 0.0, 0.0, 0.0, 0.0],
            [-1.8, 1.6, 0.0, 0.0, 0.0, 0.0],
            [1.4, 1.4, 0.0, 0.0, 0.0, 0.0],
            [-1.4, -1.4, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )[:num_class]
    logits = X @ W.T + 0.5 * rng.standard_normal((n, num_class)).astype(np.float32)
    y = np.argmax(logits, axis=1).astype(np.float32)
    return X, y


def test_oob_unavailable_raises():
    X, y = _make_regression_data(n=256, seed=1)
    b_gbdt = flc.train(
        {"device": "cpu", "objective": "regression", "verbosity": -1},
        flc.Dataset(X, label=y),
        num_boost_round=5,
    )
    with pytest.raises(flc.basic.FalcataError, match="OOB"):
        b_gbdt.oob_predictions()

    b_rf_no_oob = flc.train(
        {
            "device": "cpu",
            "boosting": "rf",
            "objective": "regression",
            "bagging_fraction": 0.7,
            "bagging_freq": 1,
            "verbosity": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=5,
    )
    with pytest.raises(flc.basic.FalcataError, match="OOB"):
        b_rf_no_oob.oob_predictions()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda_only)])
@pytest.mark.parametrize("task", ["regression", "binary", "multiclass", "multiclass_wta"])
def test_rf_oob_exact_consistency_with_per_tree_predictions(device, task):
    if task == "regression":
        X, y = _make_regression_data(n=1200, seed=41)
        params = {"objective": "regression"}
        num_class = 1
    elif task == "binary":
        X, y = _make_binary_data(n=1200, seed=43)
        params = {"objective": "binary"}
        num_class = 1
    elif task == "multiclass":
        X, y = _make_multiclass_data(n=1200, num_class=4, seed=47)
        params = {"objective": "multiclass", "num_class": 4, "rf_winner_take_all": False}
        num_class = 4
    else:
        X, y = _make_multiclass_data(n=1200, num_class=4, seed=53)
        params = {"objective": "multiclass", "num_class": 4, "rf_winner_take_all": True}
        num_class = 4

    n_trees = 15
    full_params = {
        "device": device,
        "boosting": "rf",
        "bagging_fraction": 0.65,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "compute_oob": True,
        "verbosity": -1,
        **params,
    }
    b = flc.train(full_params, flc.Dataset(X, label=y), num_boost_round=n_trees)
    oob_preds, oob_counts = b.oob_predictions(raw_score=False)
    mask = b.oob_mask()

    assert mask.shape == (n_trees, X.shape[0])
    np.testing.assert_array_equal(oob_counts, mask.sum(axis=0))
    assert np.mean(oob_counts > 0) > 0.95

    # Manually reconstruct OOB predictions from individual tree raw scores and verify exact parity.
    has_oob = oob_counts > 0
    if num_class == 1:
        acc = np.zeros(X.shape[0], dtype=np.float64)
        for t in range(n_trees):
            p_t = np.asarray(b.predict(X, raw_score=True, start_iteration=t, num_iteration=1), dtype=np.float64)
            acc += p_t * mask[t]
        expected = np.full(X.shape[0], np.nan, dtype=np.float64)
        expected[has_oob] = acc[has_oob] / oob_counts[has_oob]
        if task == "binary":
            expected[has_oob] = 1.0 / (1.0 + np.exp(-expected[has_oob]))
    else:
        acc_mc = np.zeros((X.shape[0], num_class), dtype=np.float64)
        row_idx = np.arange(X.shape[0])
        for t in range(n_trees):
            p_t = np.asarray(b.predict(X, raw_score=True, start_iteration=t, num_iteration=1), dtype=np.float64)
            if task == "multiclass_wta":
                winners = np.argmax(p_t, axis=1)
                acc_mc[row_idx, winners] += mask[t]
            else:
                acc_mc += p_t * mask[t][:, None]
        expected = np.full((X.shape[0], num_class), np.nan, dtype=np.float64)
        expected[has_oob] = acc_mc[has_oob] / oob_counts[has_oob, None]
        if task != "multiclass_wta":
            if "class_share" in str(b.dump_model().get("objective", "")):
                pos_mc = np.maximum(expected[has_oob], 0.0)
                denom = np.sum(pos_mc, axis=1, keepdims=True)
                expected[has_oob] = np.where(denom > 0.0, pos_mc / np.where(denom > 0.0, denom, 1.0), 1.0 / num_class)
            else:
                shifted = expected[has_oob] - np.max(expected[has_oob], axis=1, keepdims=True)
                ex = np.exp(shifted)
                expected[has_oob] = ex / np.sum(ex, axis=1, keepdims=True)

    np.testing.assert_allclose(oob_preds[has_oob], expected[has_oob], rtol=1e-10, atol=1e-10)
    if np.any(~has_oob):
        assert np.all(np.isnan(oob_preds[~has_oob]))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda_only)])
def test_rf_winner_take_all_exact_voting_and_serialization(device, tmp_path):
    X, y = _make_multiclass_data(n=1200, num_class=4, seed=61)
    X_tr, y_tr = X[:900], y[:900]
    X_te = X[900:]
    n_trees = 12
    params = {
        "device": device,
        "boosting": "rf",
        "objective": "multiclass",
        "num_class": 4,
        "rf_winner_take_all": True,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "num_leaves": 15,
        "verbosity": -1,
    }
    b = flc.train(params, flc.Dataset(X_tr, label=y_tr), num_boost_round=n_trees)
    p_f32 = b.predict(X_te.astype(np.float32))
    p_f64 = b.predict(X_te.astype(np.float64))

    # Manually count per-iteration argmax hard votes across trees.
    votes = np.zeros((X_te.shape[0], 4), dtype=np.float64)
    row_idx = np.arange(X_te.shape[0])
    for t in range(n_trees):
        raw_t = np.asarray(
            b.predict(X_te.astype(np.float64), raw_score=True, start_iteration=t, num_iteration=1),
            dtype=np.float64,
        )
        votes[row_idx, np.argmax(raw_t, axis=1)] += 1.0
    expected = votes / float(n_trees)

    np.testing.assert_allclose(p_f64, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p_f32, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p_f64.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)

    # Text roundtrip preserves rf_winner_take_all.
    b_txt = flc.Booster(model_str=b.model_to_string())
    np.testing.assert_allclose(b_txt.predict(X_te), expected, rtol=1e-12, atol=1e-12)

    # Binary FALB roundtrip preserves rf_winner_take_all.
    falb_path = tmp_path / "rf_wta.falb"
    b.save_model(str(falb_path), format="falb")
    b_bin = flc.Booster(model_file=str(falb_path))
    np.testing.assert_allclose(b_bin.predict(X_te), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda_only)])
@pytest.mark.parametrize("task", ["regression", "binary", "multiclass_wta"])
def test_rf_oob_score_and_permutation_importance(device, task):
    if task == "regression":
        X, y = _make_regression_data(n=1600, seed=71)
        params = {"objective": "regression"}
    elif task == "binary":
        X, y = _make_binary_data(n=1600, seed=73)
        params = {"objective": "binary"}
    else:
        X, y = _make_multiclass_data(n=1600, num_class=4, seed=79)
        params = {"objective": "multiclass", "num_class": 4, "rf_winner_take_all": True}

    X_tr, y_tr = X[:1200], y[:1200]
    X_te, y_te = X[1200:], y[1200:]
    b = flc.train(
        {
            "device": device,
            "boosting": "rf",
            "bagging_fraction": 0.7,
            "bagging_freq": 1,
            "feature_fraction": 0.85,
            "num_leaves": 31,
            "min_data_in_leaf": 10,
            "compute_oob": True,
            "verbosity": -1,
            **params,
        },
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=80,
    )

    oob_val = b.oob_score()
    test_preds = b.predict(X_te)
    test_val, _ = flc.Booster._eval_oob_metric(y_te, test_preds, "auto", str(b.dump_model().get("objective", "")))
    assert np.isfinite(oob_val)
    assert abs(oob_val - test_val) < 0.15

    imp = b.oob_feature_importance(X_tr, y_tr, n_repeats=2, seed=7)
    assert imp.shape == (6,)
    # Features 0 and 1 carry all true signal; features 2..5 are pure Gaussian noise.
    assert min(imp[0], imp[1]) > max(imp[2:]) + 0.02
