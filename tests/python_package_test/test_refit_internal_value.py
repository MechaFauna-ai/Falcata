"""A refit replaces the leaf outputs and keeps the internal values of the trees it refits."""

import os

import numpy as np
import pytest

import falcata as flc

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(os.environ.get("TASK") != "cuda", reason="needs CUDA")),
]
RF = {"boosting": "rf", "bagging_fraction": 0.6, "bagging_freq": 1}


def _data(objective):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4))
    signal = X[:, 0] + 0.5 * X[:, 1] + 0.3 * rng.normal(size=len(X))
    if objective == "binary":
        return X, (signal > 0.8).astype(float)
    if objective == "multiclass":
        return X, np.digitize(signal, [-0.8, 0.5]).astype(float)
    return X, signal + 2.0


def _train(objective, device, seed=1, **extra):
    params = {"objective": objective, "num_leaves": 7, "verbosity": -1, "num_threads": 2, "seed": seed, **extra}
    params.update(device_type=device, deterministic=device == "cuda")
    if objective == "multiclass":
        params["num_class"] = 3
    return flc.train(params, flc.Dataset(*_data(objective)), 4)


def _internal_values(booster):
    trees = booster.trees_to_dataframe()
    return trees.loc[trees["left_child"].notna(), "value"].to_numpy()


def _root_values(booster):
    trees = booster.trees_to_dataframe()
    return trees.loc[trees["node_depth"] == 1, "value"].to_numpy()


def _models(kind, device):
    if kind == "gbdt":
        return _train("regression", device)
    if kind == "breiman":
        return _train("binary", device, rf_breiman_leaves=True, **RF)
    if kind == "merged_forests":
        forests = [_train("regression", device, seed=s, **RF) for s in (1, 2)]
        return flc.merge_boosters(forests, weights=[0.3, 0.9], intercept=0.05)
    if kind == "merged_mixed":
        members = [_train("regression", device, **RF), _train("regression", device)]
        return flc.merge_boosters(members, weights=[0.3, 0.9], intercept=0.05)
    return _train(kind.removeprefix("rf_"), device, **RF)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "kind", ["rf_regression", "rf_binary", "rf_multiclass", "breiman", "merged_forests", "merged_mixed", "gbdt"]
)
def test_refit_keeps_internal_values(kind, device):
    model = _models(kind, device)
    X, y = _data("binary" if kind in ("breiman", "rf_binary") else "multiclass" if kind == "rf_multiclass" else "")
    expected = _internal_values(model)
    assert len(expected) > 0
    for decay_rate in (0.0, 0.5, 0.9, 1.0):
        refitted = model.refit(X, y, decay_rate=decay_rate)
        np.testing.assert_allclose(_internal_values(refitted), expected, rtol=1e-6, atol=1e-9)
        if kind == "rf_regression":
            # refit on the training data: the root still shows the mean of the label
            np.testing.assert_allclose(_root_values(refitted), y.mean(), atol=0.1)
