# coding: utf-8
"""Multi-target vector-leaf trees with boosting=dart and boosting=rf, on the CPU and CUDA.

The references: the scalar learner where only one target has a gradient, leaf outputs recomputed from the rows, and
the scores kept during training against the predictions of the finished model.
"""

import os

import numpy as np
import pytest

import falcata as lgb

_CUDA = pytest.param(
    "cuda",
    marks=pytest.mark.skipif(
        os.environ.get("TASK", "") != "cuda", reason="requires CUDA-enabled Falcata build (set TASK=cuda)"
    ),
)
DEVICES = pytest.mark.parametrize("device", ["cpu", _CUDA])

DART = {"boosting": "dart", "drop_rate": 0.5, "skip_drop": 0.2, "learning_rate": 0.3}
FOREST = {"boosting": "rf", "bagging_freq": 1, "bagging_fraction": 0.7, "feature_fraction": 0.8}
MODES = pytest.mark.parametrize(
    "mode",
    [
        DART,
        {**DART, "xgboost_dart_mode": True},
        {**DART, "uniform_drop": True, "bagging_freq": 1, "bagging_fraction": 0.6},
        {**DART, "feature_fraction": 0.5},
        FOREST,
        {**FOREST, "bagging_fraction": 0.4},
    ],
    ids=["dart", "dart-xgboost", "dart-uniform-bagging", "dart-feature-fraction", "rf", "rf-small-bag"],
)


def _data(n=1500, num_targets=3, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    X[rng.random((n, 8)) < 0.05] = np.nan
    F = np.nan_to_num(X)
    Y = F @ rng.normal(size=(8, num_targets)) + np.sin(3 * F[:, :1]) + rng.normal(scale=0.2, size=(n, num_targets))
    return X, Y + 0.7


def _params(device, num_targets, **extra):
    return {
        "objective": "multi_regression",
        "tree_mode": "vector_leaf",
        "num_class": num_targets,
        "num_leaves": 12,
        "min_data_in_leaf": 10,
        "device_type": device,
        "cuda_plan": "auto,nonquant_deterministic:on",
        "quant_mode": "none",
        "verbosity": -1,
        "num_threads": 2,
        "seed": 3,
        **extra,
    }


def _labels(objective, Y):
    if objective == "multiclass":
        return np.argmax(Y, axis=1)
    return (Y > 0.7).astype(float) if objective == "multi_label" else Y


@DEVICES
@MODES
def test_one_active_target_matches_scalar_training(mode, device):
    """A target without gradients adds nothing to the gain, so the trees are those of scalar training."""
    X, Y = _data()
    Y = np.stack([Y[:, 0], np.zeros(len(Y))], axis=1)
    if device == "cpu" and mode.get("bagging_fraction", 1.0) <= 0.5:
        mode = {**mode, "bagging_fraction": 0.55}  # scalar CPU training copies smaller bags, and adds in another order
    vector = lgb.train(_params(device, 2, **mode), lgb.Dataset(X, Y), 12)
    scalar_params = {**_params(device, 1, **mode), "objective": "regression", "tree_mode": "scalar"}
    scalar = lgb.train({**scalar_params, "boost_from_average": False}, lgb.Dataset(X, Y[:, 0]), 12)
    prediction = vector.predict(X)
    np.testing.assert_allclose(prediction[:, 0], scalar.predict(X), rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(prediction[:, 1], 0.0)


@DEVICES
@pytest.mark.parametrize("objective", ["multi_regression", "multiclass", "multi_label", "multi_quantile"])
@MODES
def test_scores_kept_during_training_match_the_model(mode, objective, device):
    X, Y = _data()
    y = _labels(objective, Y)
    params = _params(device, 3, objective=objective, **mode)
    if objective == "multi_quantile":
        params["quantile_alphas"] = [0.2, 0.5, 0.8]
        y = Y[:, 0]
    train = lgb.Dataset(X[:1000], y[:1000], free_raw_data=False)
    valid = lgb.Dataset(X[1000:], y[1000:], reference=train, free_raw_data=False)
    booster = lgb.Booster(params, train)
    booster.add_valid(valid, "valid")
    for _ in range(10):
        booster.update()
    booster.rollback_one_iter()
    assert booster.current_iteration() == 9
    assert booster.num_trees() == 9  # one tree per round, whatever the number of targets
    for index, rows in ((0, slice(0, 1000)), (1, slice(1000, None))):
        kept = booster._Booster__inner_predict(data_idx=index)
        np.testing.assert_allclose(kept, booster.predict(X[rows]), rtol=1e-5, atol=1e-5)
    restored = lgb.Booster(model_str=booster.model_to_string())
    np.testing.assert_allclose(restored.predict(X), booster.predict(X), rtol=1e-12)


@DEVICES
def test_forest_leaves_are_the_means_of_their_rows(device):
    X, Y = _data()
    params = _params(device, 3, boosting="rf", feature_fraction=0.5)  # no row bagging: every tree sees every row
    booster = lgb.train(params, lgb.Dataset(X, Y), 6)
    leaves = booster.predict(X, pred_leaf=True)
    trees = [np.stack([Y[leaf == own].mean(axis=0) for own in leaf]) for leaf in leaves.reshape(len(X), -1).T]
    assert len(trees) == 6
    np.testing.assert_allclose(booster.predict(X), np.mean(trees, axis=0), rtol=1e-5, atol=1e-5)


@DEVICES
@pytest.mark.parametrize("objective", ["multi_regression", "multiclass"])
def test_forest_keeps_trees_without_a_split(objective, device):
    """A round without a split is still a member of the forest: its bag's Newton step from the starting scores."""
    X, Y = _data()
    params = _params(device, 3, objective=objective, **{**FOREST, "min_data_in_leaf": 5000})
    booster = lgb.train(params, lgb.Dataset(X, _labels(objective, Y)), 8)
    assert booster.num_trees() == 8
    prediction = booster.predict(X)
    np.testing.assert_allclose(prediction, np.tile(prediction[:1], (len(X), 1)), rtol=1e-12)
    expected = Y.mean(axis=0) if objective == "multi_regression" else np.bincount(np.argmax(Y, axis=1)) / len(Y)
    np.testing.assert_allclose(prediction[0], expected, atol=0.15)


@DEVICES
@MODES
def test_the_other_tree_options_work_with_the_mode(mode, device):
    X, Y = _data()
    X[:, 7] = np.random.default_rng(1).integers(0, 12, len(X))
    params = _params(device, 3, lambda_l1=0.5, path_smooth=2.0, feature_fraction_bynode=0.7, **mode)
    booster = lgb.train(params, lgb.Dataset(X, Y, categorical_feature=[7]), 15)
    assert np.mean((booster.predict(X) - Y) ** 2) < 0.8 * np.mean((Y - Y.mean(axis=0)) ** 2)


@pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="requires CUDA-enabled Falcata build (set TASK=cuda)")
@pytest.mark.parametrize("objective", ["multi_regression", "multiclass", "multi_label"])
@pytest.mark.parametrize("mode", [DART, {"boosting": "rf", "feature_fraction": 0.6}], ids=["dart", "rf"])
def test_cuda_matches_the_cpu(mode, objective):
    """Without row bagging: the two devices draw different bags."""
    X, Y = _data()
    y = _labels(objective, Y)
    cpu, cuda = (
        lgb.train(_params(device, 3, objective=objective, **mode), lgb.Dataset(X, y), 10).predict(X)
        for device in ("cpu", "cuda")
    )
    np.testing.assert_allclose(cuda, cpu, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("boosting", ["dart", "rf"])
def test_multi_gpu_is_refused(boosting):
    X, Y = _data(200)
    params = _params("cuda", 3, **{**(DART if boosting == "dart" else FOREST), "num_gpu": 2})
    with pytest.raises(lgb.basic.FalcataError, match="num_gpu=1"):
        lgb.train(params, lgb.Dataset(X, Y), 1)
