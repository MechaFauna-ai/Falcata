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
    test_preds = np.asarray(b.predict(X_te), dtype=np.float64)
    if task == "regression":
        test_val = float(np.sqrt(np.mean((test_preds - y_te) ** 2)))
    elif task == "binary":
        pos = y_te > 0.5
        order = np.argsort(test_preds)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(order) + 1, dtype=np.float64)
        n_pos = int(np.sum(pos))
        test_val = float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) * 0.5) / (n_pos * (len(y_te) - n_pos)))
    else:
        test_val = float(np.mean(np.argmax(test_preds, axis=1) == y_te.astype(np.int64)))
    assert np.isfinite(oob_val)
    assert abs(oob_val - test_val) < 0.15

    # Zero-arg oob_score() and oob_feature_importance() work directly from C++ stored oob_labels_ even after free_dataset().
    b.free_dataset()
    assert b.oob_score() == pytest.approx(oob_val, rel=1e-12)
    imp = b.oob_feature_importance(X_tr, n_repeats=2, seed=7)
    imp_explicit = b.oob_feature_importance(X_tr, y_tr, n_repeats=2, seed=7)
    np.testing.assert_allclose(imp, imp_explicit, rtol=1e-12, atol=1e-12)
    assert imp.shape == (6,)
    # Features 0 and 1 carry all true signal; features 2..5 are pure Gaussian noise.
    assert min(imp[0], imp[1]) > max(imp[2:]) + 0.02


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda_only)])
def test_rf_winner_take_all_validation_eval_and_custom_feval_match_predict(device):
    X, y = _make_multiclass_data(n=900, num_class=4, seed=88)
    X_tr, y_tr = X[:600], y[:600]
    X_va, y_va = X[600:], y[600:]
    dtr = flc.Dataset(X_tr, label=y_tr)
    dva = flc.Dataset(X_va, label=y_va, reference=dtr)

    feval_last_preds = {}

    def custom_eval(preds, dataset):
        feval_last_preds["preds"] = np.asarray(preds, dtype=np.float64)
        err = float(np.mean(np.argmax(feval_last_preds["preds"], axis=1) != dataset.get_label()))
        return "custom_err", err, False

    evals_result = {}
    bst = flc.train(
        {
            "boosting": "rf",
            "device": device,
            "objective": "multiclass",
            "num_class": 4,
            "metric": ["multi_error", "multi_logloss"],
            "num_leaves": 31,
            "min_data_in_leaf": 10,
            "bagging_freq": 1,
            "bagging_fraction": 0.7,
            "feature_fraction": 0.8,
            "rf_winner_take_all": True,
            "bagging_seed": 21,
            "feature_fraction_seed": 22,
            "verbosity": -1,
        },
        dtr,
        num_boost_round=15,
        valid_sets=[dva],
        valid_names=["valid"],
        feval=custom_eval,
        callbacks=[flc.record_evaluation(evals_result)],
    )
    preds = bst.predict(X_va)
    # Custom feval (backed by GetPredictAt) must receive exact hard-vote probabilities.
    np.testing.assert_allclose(feval_last_preds["preds"], preds, rtol=1e-12, atol=1e-12)
    # Built-in validation multi_error (counts ties against true class) and multi_logloss must match hard-vote predict().
    true_probs = preds[np.arange(len(y_va)), y_va.astype(int)]
    expected_err = float(np.mean(np.sum(preds >= true_probs[:, None], axis=1) > 1))
    eps = 1e-15
    expected_ll = float(-np.mean(np.log(np.clip(true_probs, eps, 1.0))))
    np.testing.assert_allclose(evals_result["valid"]["multi_error"][-1], expected_err, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(evals_result["valid"]["multi_logloss"][-1], expected_ll, rtol=1e-6, atol=1e-6)


def test_oob_feature_importance_handles_single_leaf_trees():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(120, 4)).astype(np.float32)
    y = rng.normal(size=120).astype(np.float32)
    bst = flc.train(
        {
            "boosting": "rf",
            "device": "cpu",
            "objective": "regression",
            "num_leaves": 15,
            "min_data_in_leaf": 200,  # forces every tree to be a single-leaf root
            "bagging_freq": 1,
            "bagging_fraction": 0.65,
            "compute_oob": True,
            "verbosity": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=10,
    )
    imp = bst.oob_feature_importance(X, y, n_repeats=1, seed=3)
    assert imp.shape == (4,)
    np.testing.assert_allclose(imp, 0.0, atol=1e-12)


@pytest.mark.parametrize(
    "obj_params",
    [
        {"objective": "poisson"},
        {"objective": "regression", "reg_sqrt": True},
    ],
)
def test_oob_feature_importance_preserves_non_identity_output_transform(obj_params):
    rng = np.random.default_rng(45)
    n = 600
    X = rng.normal(size=(n, 4)).astype(np.float32)
    # Feature 0 is pure signal, features 1..3 are unused/noise; labels strictly positive.
    y = np.exp(0.8 * X[:, 0] + 1.0 + rng.normal(scale=0.1, size=n)).astype(np.float32)
    bst = flc.train(
        {
            "boosting": "rf",
            "device": "cpu",
            **obj_params,
            "num_leaves": 15,
            "min_data_in_leaf": 15,
            "bagging_freq": 1,
            "bagging_fraction": 0.65,
            "compute_oob": True,
            "bagging_seed": 11,
            "verbosity": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=25,
    )
    # Permuting an unused/independent noise column must not yield a fake transform-mismatch delta.
    imp = bst.oob_feature_importance(X, y, n_repeats=2, seed=5)
    assert imp[0] > max(imp[1:]) + 0.1
    assert abs(imp[3]) < 0.25 * imp[0]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda_only)])
@pytest.mark.parametrize("wta", [False, True])
def test_rf_oob_rollback_one_iter_reverses_oob_state(device, wta):
    X, y = _make_multiclass_data(n=500, num_class=3, seed=64)
    params = {
        "boosting": "rf",
        "device": device,
        "objective": "multiclass",
        "num_class": 3,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "bagging_freq": 1,
        "bagging_fraction": 0.65,
        "feature_fraction": 0.8,
        "compute_oob": True,
        "rf_winner_take_all": wta,
        "bagging_seed": 31,
        "feature_fraction_seed": 32,
        "verbosity": -1,
    }
    # Train 9 rounds and compare against 10 rounds rolled back by 1.
    d9 = flc.Dataset(X, label=y)
    b9 = flc.Booster(params, d9)
    for _ in range(9):
        b9.update()
    p9, m9 = b9.oob_predictions(raw_score=False)

    d10 = flc.Dataset(X, label=y)
    b10 = flc.Booster(params, d10)
    for _ in range(10):
        b10.update()
    b10.rollback_one_iter()
    p10_rb, m10_rb = b10.oob_predictions(raw_score=False)

    assert m10_rb.shape == m9.shape
    np.testing.assert_array_equal(m10_rb, m9)
    valid = ~np.isnan(p9[:, 0])
    np.testing.assert_allclose(p10_rb[valid], p9[valid], rtol=1e-10, atol=1e-10)
    # Also verify oob_feature_importance works cleanly after rollback (tree count matches mask rows).
    imp = b10.oob_feature_importance(X, y, n_repeats=1, seed=9)
    assert imp.shape == (6,)


def test_rf_oob_preserved_after_early_stopping_and_linear_tree():
    X, y = _make_regression_data(n=800, seed=105)
    X_tr, y_tr = X[:600], y[:600]
    X_va, y_va = X[600:], y[600:]
    dtr = flc.Dataset(X_tr, label=y_tr)
    dva = flc.Dataset(X_va, label=y_va, reference=dtr)

    # Early stopping truncates model to best_iteration < num_boost_round when keep_training_booster=False.
    bst_es = flc.train(
        {
            "boosting": "rf",
            "device": "cpu",
            "objective": "regression",
            "num_leaves": 15,
            "min_data_in_leaf": 10,
            "bagging_freq": 1,
            "bagging_fraction": 0.65,
            "compute_oob": True,
            "bagging_seed": 7,
            "verbosity": -1,
        },
        dtr,
        num_boost_round=25,
        valid_sets=[dva],
        callbacks=[flc.early_stopping(stopping_rounds=2, verbose=False)],
        keep_training_booster=False,
    )
    preds_es, counts_es = bst_es.oob_predictions()
    mask_es = bst_es.oob_mask()
    expected_iters = bst_es.best_iteration if bst_es.best_iteration > 0 else bst_es.num_trees()
    assert mask_es.shape == (expected_iters, X_tr.shape[0])
    np.testing.assert_array_equal(counts_es, mask_es.sum(axis=0))
    assert np.isfinite(bst_es.oob_score())
    imp_es = bst_es.oob_feature_importance(X_tr, n_repeats=1, seed=3)
    assert imp_es.shape == (6,)
    assert min(imp_es[0], imp_es[1]) > max(imp_es[2:]) + 0.05

    # Linear-tree RF OOB permutation importance evaluates exact linear leaf models in C++.
    bst_lin = flc.train(
        {
            "boosting": "rf",
            "device": "cpu",
            "objective": "regression",
            "linear_tree": True,
            "num_leaves": 8,
            "min_data_in_leaf": 20,
            "bagging_freq": 1,
            "bagging_fraction": 0.65,
            "compute_oob": True,
            "bagging_seed": 13,
            "verbosity": -1,
        },
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=12,
    )
    imp_lin = bst_lin.oob_feature_importance(X_tr, y_tr, n_repeats=2, seed=5)
    assert min(imp_lin[0], imp_lin[1]) > max(imp_lin[2:]) + 0.2


def test_rf_oob_init_model_offset_voting_freeze_and_scalar_metric_guard():
    X, y = _make_multiclass_data(n=600, num_class=3, seed=131)
    base_params = {
        "boosting": "rf",
        "device": "cpu",
        "objective": "multiclass",
        "num_class": 3,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "bagging_freq": 1,
        "bagging_fraction": 0.65,
        "compute_oob": True,
        "bagging_seed": 17,
        "verbosity": -1,
    }
    b_init = flc.train(base_params, flc.Dataset(X, label=y), num_boost_round=6, keep_training_booster=True)
    # Toggling rf_winner_take_all after OOB iterations have accumulated must be rejected.
    with pytest.raises(flc.basic.FalcataError, match="rf_winner_take_all"):
        b_init.reset_parameter({"rf_winner_take_all": True})
    # Scalar metrics must be rejected on multiclass OOB predictions.
    with pytest.raises(flc.basic.FalcataError, match="single-output"):
        b_init.oob_score(metric="rmse")

    # Resetting training data via update(train_set=...) clears OOB accumulators while keeping prior trees;
    # oob_start_iter_ must align OOB permutation importance with the newly appended trees.
    new_ds = flc.Dataset(X, label=y)
    b_init.update(train_set=new_ds)
    for _ in range(7):
        b_init.update()
    assert b_init.oob_mask().shape == (8, X.shape[0])
    imp_cont = b_init.oob_feature_importance(X, y, n_repeats=1, seed=5)
    assert min(imp_cont[0], imp_cont[1]) > max(imp_cont[2:]) + 0.02

    # Enabling compute_oob via reset_parameter before the first update() must initialize OOB state.
    no_oob_params = dict(base_params)
    no_oob_params["compute_oob"] = False
    b_late = flc.Booster(no_oob_params, flc.Dataset(X, label=y))
    b_late.reset_parameter({"compute_oob": True})
    for _ in range(5):
        b_late.update()
    assert b_late.oob_mask().shape == (5, X.shape[0])
    assert np.isfinite(b_late.oob_score())

    # Shuffling models invalidates OOB state so stale masks are never paired with reordered trees.
    b_late.shuffle_models(0, 5)
    with pytest.raises(flc.basic.FalcataError, match="OOB"):
        b_late.oob_predictions()
