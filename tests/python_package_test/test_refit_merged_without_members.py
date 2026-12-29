"""Refit of merged models that do not say which trees belong to which member, such as those saved by 1.4.0."""

import os

import numpy as np
import pytest

import falcata as flc

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(os.environ.get("TASK") != "cuda", reason="needs CUDA")),
]
FOREST = {"boosting": "rf", "bagging_fraction": 0.6, "bagging_freq": 1}
LOG_LINK = ("poisson", "gamma", "tweedie")


def _data(objective, mean, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(1200, 5))
    signal = X[:, 0] * X[:, 1]
    if objective == "gamma":
        return X, np.exp(0.3 * signal + mean) * rng.gamma(5, 0.2, len(X))
    if objective in LOG_LINK:
        return X, rng.poisson(np.exp(0.3 * signal + mean)).astype(float)
    if objective == "multiclass":
        return X, np.digitize(signal, [-0.4, 0.5])
    return X, signal + mean + 0.3 * rng.normal(size=len(X))


def _loss(objective, y, pred):
    if objective == "multiclass":
        return -np.mean(np.log(pred[np.arange(len(y)), y]))
    if objective in LOG_LINK:
        return np.sqrt(np.mean((pred / np.mean(y) - y / np.mean(y)) ** 2))
    return np.sqrt(np.mean((pred - y) ** 2))


def _train(objective, X, y, device, rounds, **extra):
    params = {
        "objective": objective,
        "num_leaves": 15,
        "verbosity": -1,
        "device_type": device,
        "num_threads": 2,
        **extra,
    }
    if objective == "multiclass":
        params["num_class"] = 3
    if device == "cuda":
        params["deterministic"] = True
    return flc.train(params, flc.Dataset(X, y), rounds)


def _without_members(booster):
    """Leave only the trees, as in a file from 1.4.0."""
    lines = booster.model_to_string().split("\n")
    return flc.Booster(model_str="\n".join(line for line in lines if not line.startswith("merged_members=")))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("order", ["gbdt gbdt", "gbdt rf", "rf gbdt"])
@pytest.mark.parametrize(
    ("objective", "mean"),
    [("regression", 0), ("regression", 50), ("regression_l1", 50), ("poisson", 2), ("poisson", 9), ("gamma", -3),
     ("tweedie", 6), ("multiclass", 0)],
)  # fmt: skip
def test_refit_keeps_the_quality_of_a_merged_model(objective, mean, order, device):
    X, y = _data(objective, mean, seed=1)
    if objective == "multiclass" and "rf" in order:
        pytest.skip("class shares do not merge with a softmax model")
    members = [
        _train(objective, X, y, device, 10, **FOREST)
        if family == "rf"
        else _train(objective, X, y, device, 40, seed=i, feature_fraction=0.8)
        for i, family in enumerate(order.split())
    ]
    X_refit, y_refit = _data(objective, mean, seed=2)
    X_test, y_test = _data(objective, mean, seed=3)
    for weights in ([0.5, 0.5], [0.2, 0.8]):
        merged = _without_members(flc.merge_boosters(members, weights=weights))
        before = _loss(objective, y_test, merged.predict(X_test))
        for decay_rate in (0.9, 0.5, 0.0):
            refitted = merged.refit(X_refit, y_refit, decay_rate=decay_rate)
            # regression with mean 50 at 0.9: 5 times the loss in 1.4.0; poisson with mean 9: NaN
            assert _loss(objective, y_test, refitted.predict(X_test)) < 1.15 * before + 0.01
        np.testing.assert_array_equal(
            merged.refit(X_refit, y_refit, decay_rate=1.0).predict(X_test), merged.predict(X_test)
        )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("objective", "mean"), [("regression", 50), ("poisson", 9)])
def test_such_a_model_as_a_member_of_another_merge(objective, mean, device):
    X, y = _data(objective, mean, seed=1)
    a, b, c = (_train(objective, X, y, device, 40, seed=i, feature_fraction=0.8) for i in range(3))
    inner = _without_members(flc.merge_boosters([a, b], weights=[0.5, 0.5]))
    X_refit, y_refit = _data(objective, mean, seed=2)
    X_test, y_test = _data(objective, mean, seed=3)
    for merged in (
        flc.merge_boosters([inner], weights=[1.0]),
        flc.merge_boosters([inner, c], weights=[0.5, 0.5]),
        flc.merge_boosters([c, inner], weights=[0.3, 0.7]),
    ):
        before = _loss(objective, y_test, merged.predict(X_test))
        for decay_rate in (0.9, 0.5, 0.0):
            refitted = merged.refit(X_refit, y_refit, decay_rate=decay_rate)
            assert _loss(objective, y_test, refitted.predict(X_test)) < 1.15 * before + 0.01


@pytest.mark.parametrize("device", DEVICES)
def test_an_intercept_for_one_class(device):
    X, y = _data("multiclass", 0, seed=1)
    members = [_train("multiclass", X, y, device, 40, seed=i, feature_fraction=0.8) for i in range(2)]
    X_refit, y_refit = _data("multiclass", 0, seed=2)
    X_test, y_test = _data("multiclass", 0, seed=3)
    losses = []
    for intercept in (None, [1e-6, 0.0, 0.0]):  # the first tree of that class has shrinkage 1 then
        merged = _without_members(flc.merge_boosters(members, weights=[0.5, 0.5], class_intercepts=intercept))
        losses.append(_loss("multiclass", y_test, merged.refit(X_refit, y_refit).predict(X_test)))
        assert losses[-1] < _loss("multiclass", y_test, merged.predict(X_test))
    assert losses[1] == pytest.approx(losses[0], rel=0.03)


@pytest.mark.parametrize("device", DEVICES)
def test_the_training_score_is_that_of_the_refitted_model(device):
    X, y = _data("regression", 50, seed=1)
    members = [_train("regression", X, y, device, 20, seed=i, feature_fraction=0.8) for i in range(2)]
    merged = _without_members(flc.merge_boosters(members, weights=[0.5, 0.5]))
    refitted = merged.refit(X, y, dataset_params={"metric": "l2"})
    assert refitted.eval_train()[0][2] == pytest.approx(np.mean((refitted.predict(X) - y) ** 2), rel=1e-4)


def test_a_binary_model_without_counts():
    X, y = _data("regression", 50, seed=1)
    members = [_train("regression", X, y, "cpu", 20, seed=i, feature_fraction=0.8) for i in range(2)]
    text = _without_members(flc.merge_boosters(members, weights=[0.5, 0.5])).model_to_string()
    text = "\n".join(
        line.split("=")[0] + "=" + " ".join("0" for _ in line.split("=")[1].split())
        if line.startswith(("leaf_count=", "internal_count="))
        else line
        for line in text.split("\n")
    )
    text = "\n".join(line for line in text.split("\n") if not line.startswith("tree_sizes="))
    merged = flc.Booster(model_str=text)
    assert _loss("regression", y, merged.refit(X, y).predict(X)) < 1.5 * _loss("regression", y, merged.predict(X))
