"""Tests for in-memory C++ Booster cloning (FLC_BoosterClone)."""

import copy
import gc

import numpy as np
import pytest

import falcata as flc
from falcata.compat import pd_DataFrame

try:
    import pandas as pd

    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


def _make_regression_data(n_train=300, n_test=60, n_features=6, seed=0):
    rng = np.random.default_rng(seed)
    X_train = rng.normal(size=(n_train, n_features))
    X_test = rng.normal(size=(n_test, n_features))
    y_train = 2.0 * X_train[:, 0] - 1.5 * X_train[:, 1] + 0.5 * X_train[:, 2] + rng.normal(scale=0.2, size=n_train)
    y_test = 2.0 * X_test[:, 0] - 1.5 * X_test[:, 1] + 0.5 * X_test[:, 2] + rng.normal(scale=0.2, size=n_test)
    return X_train, y_train, X_test, y_test


def _make_binary_data(n_train=300, n_test=60, n_features=6, seed=1):
    rng = np.random.default_rng(seed)
    X_train = rng.normal(size=(n_train, n_features))
    X_test = rng.normal(size=(n_test, n_features))
    y_train = (X_train[:, 0] - 0.8 * X_train[:, 1] + rng.normal(scale=0.3, size=n_train) > 0).astype(np.float64)
    y_test = (X_test[:, 0] - 0.8 * X_test[:, 1] + rng.normal(scale=0.3, size=n_test) > 0).astype(np.float64)
    return X_train, y_train, X_test, y_test


def _make_multiclass_data(n_train=360, n_test=60, n_features=6, num_class=4, seed=2):
    rng = np.random.default_rng(seed)
    X_train = rng.normal(size=(n_train, n_features))
    X_test = rng.normal(size=(n_test, n_features))
    logits_train = X_train[:, :num_class] + rng.normal(scale=0.25, size=(n_train, num_class))
    logits_test = X_test[:, :num_class] + rng.normal(scale=0.25, size=(n_test, num_class))
    y_train = np.argmax(logits_train, axis=1)
    y_test = np.argmax(logits_test, axis=1)
    return X_train, y_train, X_test, y_test


def _assert_clone_exact_parity(src, cloned, X_test, check_contrib=True):
    assert cloned is not src
    assert cloned.num_trees() == src.num_trees()
    assert cloned.current_iteration() == src.current_iteration()
    assert cloned.feature_name() == src.feature_name()
    assert cloned.model_to_string() == src.model_to_string()
    assert cloned.dump_model() == src.dump_model()

    np.testing.assert_array_equal(cloned.predict(X_test), src.predict(X_test))
    np.testing.assert_array_equal(
        cloned.predict(X_test, raw_score=True),
        src.predict(X_test, raw_score=True),
    )
    np.testing.assert_array_equal(
        cloned.predict(X_test, pred_leaf=True),
        src.predict(X_test, pred_leaf=True),
    )
    if check_contrib:
        np.testing.assert_array_equal(
            cloned.predict(X_test, pred_contrib=True),
            src.predict(X_test, pred_contrib=True),
        )


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass", "rf", "dart"])
def test_deepcopy_and_train_detach_parity(task):
    if task == "regression":
        X_train, y_train, X_test, _ = _make_regression_data()
        params = {
            "objective": "regression",
            "boosting_type": "gbdt",
            "num_leaves": 15,
            "learning_rate": 0.1,
            "monotone_constraints": [1, 0, -1, 0, 0, 0],
        }
    elif task == "binary":
        X_train, y_train, X_test, _ = _make_binary_data()
        params = {
            "objective": "binary",
            "boosting_type": "gbdt",
            "num_leaves": 15,
            "learning_rate": 0.1,
        }
    elif task == "multiclass":
        X_train, y_train, X_test, _ = _make_multiclass_data()
        params = {
            "objective": "multiclass",
            "num_class": 4,
            "boosting_type": "gbdt",
            "num_leaves": 11,
            "learning_rate": 0.1,
        }
    elif task == "rf":
        X_train, y_train, X_test, _ = _make_binary_data(seed=10)
        params = {
            "objective": "binary",
            "boosting_type": "rf",
            "bagging_freq": 1,
            "bagging_fraction": 0.8,
            "feature_fraction": 0.8,
            "num_leaves": 11,
        }
    else:
        X_train, y_train, X_test, _ = _make_binary_data(seed=20)
        params = {
            "objective": "binary",
            "boosting_type": "dart",
            "drop_rate": 0.25,
            "num_leaves": 11,
            "learning_rate": 0.1,
        }

    params.update({"device_type": "cpu", "deterministic": True, "seed": 42, "num_threads": 2, "verbose": -1})

    bst_kept = flc.train(
        params,
        flc.Dataset(X_train, label=y_train),
        num_boost_round=20,
        keep_training_booster=True,
    )
    bst_detached = flc.train(
        params,
        flc.Dataset(X_train, label=y_train),
        num_boost_round=20,
        keep_training_booster=False,
    )

    _assert_clone_exact_parity(bst_kept, bst_detached, X_test)
    assert bst_detached.params == bst_kept.params

    # copy.deepcopy and copy.copy on both training booster and detached booster
    for src in (bst_kept, bst_detached):
        cloned = copy.deepcopy(src)
        _assert_clone_exact_parity(src, cloned, X_test)
        assert cloned.best_iteration == src.best_iteration
        assert cloned.best_score == src.best_score
        assert cloned.params["objective"] == params["objective"]

        shallow = copy.copy(src)
        _assert_clone_exact_parity(src, shallow, X_test)

        # Mutating the clone does not affect the original
        before_src_str = src.model_to_string()
        cloned.shuffle_models(0, 10)
        assert cloned.model_to_string() != before_src_str
        assert src.model_to_string() == before_src_str


def test_train_early_stopping_best_iteration_truncation():
    rng = np.random.default_rng(7)
    X_train = rng.normal(size=(200, 6))
    y_train = X_train[:, 0] + rng.normal(scale=1.5, size=200)
    X_valid = rng.normal(size=(150, 6))
    y_valid = X_valid[:, 0] + rng.normal(scale=1.5, size=150)

    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 31,
        "min_data_in_leaf": 5,
        "learning_rate": 0.3,
        "device_type": "cpu",
        "deterministic": True,
        "seed": 42,
        "num_threads": 2,
        "verbose": -1,
    }

    dtrain_a = flc.Dataset(X_train, label=y_train)
    dvalid_a = flc.Dataset(X_valid, label=y_valid, reference=dtrain_a)
    bst_kept = flc.train(
        params,
        dtrain_a,
        num_boost_round=80,
        valid_sets=[dvalid_a],
        callbacks=[flc.early_stopping(stopping_rounds=5, verbose=False)],
        keep_training_booster=True,
    )

    dtrain_b = flc.Dataset(X_train, label=y_train)
    dvalid_b = flc.Dataset(X_valid, label=y_valid, reference=dtrain_b)
    bst_detached = flc.train(
        params,
        dtrain_b,
        num_boost_round=80,
        valid_sets=[dvalid_b],
        callbacks=[flc.early_stopping(stopping_rounds=5, verbose=False)],
        keep_training_booster=False,
    )

    assert bst_kept.best_iteration > 0
    assert bst_kept.best_iteration < bst_kept.current_iteration()
    assert bst_detached.best_iteration == bst_kept.best_iteration
    assert bst_detached.best_score == bst_kept.best_score
    assert bst_detached.current_iteration() == bst_kept.best_iteration
    assert bst_detached.num_trees() == bst_kept.best_iteration

    assert bst_detached.model_to_string() == bst_kept.model_to_string(num_iteration=bst_kept.best_iteration)
    assert bst_detached.dump_model() == bst_kept.dump_model(num_iteration=bst_kept.best_iteration)
    np.testing.assert_array_equal(
        bst_detached.predict(X_valid),
        bst_kept.predict(X_valid, num_iteration=bst_kept.best_iteration),
    )

    # deepcopy preserves best_iteration and best_score
    copied = copy.deepcopy(bst_kept)
    assert copied.best_iteration == bst_kept.best_iteration
    assert copied.best_score == bst_kept.best_score
    assert copied.num_trees() == bst_kept.num_trees()
    np.testing.assert_array_equal(copied.predict(X_valid), bst_kept.predict(X_valid))
    assert copied.model_to_string() == bst_kept.model_to_string()


def test_linear_tree_clone():
    X_train, y_train, X_test, _ = _make_regression_data(seed=33)
    params = {
        "objective": "regression",
        "linear_tree": True,
        "num_leaves": 7,
        "min_data_in_leaf": 15,
        "learning_rate": 0.1,
        "device_type": "cpu",
        "deterministic": True,
        "seed": 42,
        "num_threads": 2,
        "verbose": -1,
    }
    bst_kept = flc.train(
        params,
        flc.Dataset(X_train, label=y_train, params={"linear_tree": True}),
        num_boost_round=15,
        keep_training_booster=True,
    )
    bst_detached = flc.train(
        params,
        flc.Dataset(X_train, label=y_train, params={"linear_tree": True}),
        num_boost_round=15,
        keep_training_booster=False,
    )
    # Linear trees do not support pred_contrib.
    _assert_clone_exact_parity(bst_kept, bst_detached, X_test, check_contrib=False)

    copied = copy.deepcopy(bst_kept)
    _assert_clone_exact_parity(bst_kept, copied, X_test, check_contrib=False)


@pytest.mark.skipif(not HAS_PANDAS, reason="pandas is not installed")
def test_pandas_categorical_clone():
    rng = np.random.default_rng(55)
    n = 300
    df = pd_DataFrame(
        {
            "num0": rng.normal(size=n),
            "cat0": pd.Categorical(rng.choice(["red", "green", "blue", "yellow"], size=n)),
            "cat1": pd.Categorical(rng.choice(["low", "mid", "high"], size=n)),
        }
    )
    y = (df["num0"].to_numpy() + (df["cat0"] == "red").astype(float).to_numpy() > 0.3).astype(np.float64)

    params = {
        "objective": "binary",
        "num_leaves": 11,
        "learning_rate": 0.1,
        "device_type": "cpu",
        "deterministic": True,
        "seed": 42,
        "num_threads": 2,
        "verbose": -1,
    }
    bst_kept = flc.train(params, flc.Dataset(df, label=y), num_boost_round=15, keep_training_booster=True)
    bst_detached = flc.train(params, flc.Dataset(df, label=y), num_boost_round=15, keep_training_booster=False)

    assert bst_detached.pandas_categorical == bst_kept.pandas_categorical
    assert bst_detached.pandas_categorical is not bst_kept.pandas_categorical
    _assert_clone_exact_parity(bst_kept, bst_detached, df)

    copied = copy.deepcopy(bst_kept)
    assert copied.pandas_categorical == bst_kept.pandas_categorical
    assert copied.pandas_categorical is not bst_kept.pandas_categorical
    _assert_clone_exact_parity(bst_kept, copied, df)

    # Mutating copied pandas_categorical does not affect source
    copied.pandas_categorical[0].append("purple")
    assert "purple" not in bst_kept.pandas_categorical[0]


def test_custom_objective_and_free_dataset():
    X_train, y_train, X_test, _ = _make_regression_data(seed=77)

    def custom_mse(preds, train_data):
        labels = train_data.get_label()
        grad = preds - labels
        hess = np.ones_like(grad)
        return grad, hess

    params = {
        "objective": custom_mse,
        "num_leaves": 7,
        "learning_rate": 0.1,
        "device_type": "cpu",
        "deterministic": True,
        "seed": 42,
        "num_threads": 2,
        "verbose": -1,
    }
    bst_kept = flc.train(params, flc.Dataset(X_train, label=y_train), num_boost_round=10, keep_training_booster=True)
    bst_detached = flc.train(
        params, flc.Dataset(X_train, label=y_train), num_boost_round=10, keep_training_booster=False
    )
    _assert_clone_exact_parity(bst_kept, bst_detached, X_test)

    copied = copy.deepcopy(bst_kept)
    _assert_clone_exact_parity(bst_kept, copied, X_test)

    expected_str = bst_kept.model_to_string()
    expected_pred = bst_kept.predict(X_test)
    bst_kept.free_dataset()
    gc.collect()
    assert bst_kept.model_to_string() == expected_str
    np.testing.assert_array_equal(bst_kept.predict(X_test), expected_pred)
    with pytest.raises(AttributeError, match="train_set"):
        bst_kept.update()
    with pytest.raises(flc.basic.FalcataError, match="no training data"):
        bst_kept.reset_parameter({"objective": "huber"})


def test_clone_loaded_model_and_falb_without_stats():
    X_train, y_train, X_test, _ = _make_regression_data(seed=88)
    params = {
        "objective": "regression",
        "num_leaves": 11,
        "learning_rate": 0.1,
        "device_type": "cpu",
        "deterministic": True,
        "seed": 42,
        "num_threads": 2,
        "verbose": -1,
    }
    trained = flc.train(params, flc.Dataset(X_train, label=y_train), num_boost_round=12)

    # Clone a model loaded from text (config_ is null; exercises loaded_parameter_ fallback)
    loaded_txt = flc.Booster(model_str=trained.model_to_string())
    cloned_txt = copy.deepcopy(loaded_txt)
    _assert_clone_exact_parity(loaded_txt, cloned_txt, X_test)
    assert cloned_txt.params == loaded_txt.params

    # Clone a model loaded from FALB without stats/diagnostics:
    # preserves TreeSHAP refusal and split-importance fallback.
    falb_bytes = trained.model_to_binary(with_stats=False, with_diagnostics=False)
    loaded_falb = flc.Booster(model_bin=falb_bytes)
    cloned_falb = copy.deepcopy(loaded_falb)
    _assert_clone_exact_parity(loaded_falb, cloned_falb, X_test, check_contrib=False)
    assert np.array_equal(
        cloned_falb.feature_importance(importance_type="split"),
        loaded_falb.feature_importance(importance_type="split"),
    )
    assert cloned_falb.feature_importance(importance_type="split").sum() > 0
    with pytest.raises(flc.basic.FalcataError, match="WITHOUT structural stats"):
        cloned_falb.predict(X_test, pred_contrib=True)


def test_clone_init_model_and_free_dataset_with_valid():
    X_train, y_train, X_test, y_test = _make_regression_data(seed=99)
    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 9,
        "learning_rate": 0.1,
        "device_type": "cpu",
        "deterministic": True,
        "seed": 42,
        "num_threads": 2,
        "verbose": -1,
    }
    dtrain = flc.Dataset(X_train, label=y_train, free_raw_data=False)
    dvalid = flc.Dataset(X_test, label=y_test, reference=dtrain, free_raw_data=False)
    base = flc.train(params, dtrain, num_boost_round=6)
    continued = flc.train(
        params,
        dtrain,
        num_boost_round=6,
        valid_sets=[dvalid],
        init_model=base,
        keep_training_booster=True,
    )
    assert continued.num_trees() == 12

    copied = copy.deepcopy(continued)
    _assert_clone_exact_parity(continued, copied, X_test)

    expected_pred = continued.predict(X_test)
    expected_str = continued.model_to_string()
    continued.free_dataset()
    gc.collect()
    np.testing.assert_array_equal(continued.predict(X_test), expected_pred)
    assert continued.model_to_string() == expected_str
    assert continued.eval_valid() == []
    with pytest.raises(flc.basic.FalcataError, match="Cannot add validation data"):
        continued.add_valid(dvalid, "valid_after_free")
