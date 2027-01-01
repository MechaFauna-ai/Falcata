"""Training goes on when monotone_constraints are those that the existing trees were trained with.

With missing values, the methods intermediate and advanced can build trees that break the constraint. Continuing from
them, a parameter schedule and a refit must work; only a changed or new constraint is checked against the trees.
"""

import os

import numpy as np
import pytest

import falcata as flc
from falcata.basic import FalcataError

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(os.environ.get("TASK") != "cuda", reason="needs CUDA")),
]
CONSTRAINTS = [1, -1, 0, 0]
CONFLICT = "violates monotone_constraints"


@pytest.mark.parametrize("method", ["basic", "intermediate", "advanced"])
def test_equal_weights_train_the_model_of_no_weights(method):
    """A feature that the parent leaf could not split on has no histogram; revising a leaf's split read an old one."""
    for seed in range(5):
        rng = np.random.default_rng(seed)
        X = np.round(rng.normal(size=(3000, 8)) * 3)
        X[:, 3:] = rng.random((3000, 5)) < 0.03
        y = (
            X[:, 0]
            - X[:, 1]
            + np.sin(3 * X[:, 2] * X[:, 0])
            + X[:, 3:] @ rng.normal(size=5) * 3
            + rng.normal(size=3000)
        )
        params = {
            "num_leaves": 31,
            "min_data_in_leaf": 20,
            "min_sum_hessian_in_leaf": 0,
            "monotone_constraints": [1, -1] + [0] * 6,
            "monotone_constraints_method": method,
            "feature_pre_filter": False,
            "device_type": "cpu",
            "num_threads": 1,
            "verbosity": -1,
        }
        plain, weighted = (flc.train(params, flc.Dataset(X, y, weight=w), 10) for w in (None, np.full(3000, 2.0)))
        np.testing.assert_allclose(weighted.predict(X), plain.predict(X), atol=1e-9)
        leaves = weighted.predict(X, pred_leaf=True)
        assert min(np.unique(tree, return_counts=True)[1].min() for tree in leaves.T) >= 20


@pytest.fixture(scope="module")
def data():
    rng = np.random.RandomState(0)
    X = rng.randn(3000, 4)
    y = X[:, 0] - X[:, 1] + np.sin(2 * X[:, 2]) + 0.5 * rng.randn(3000)
    X[rng.rand(3000, 4) < 0.05] = np.nan
    return X, y


def _params(device, method="intermediate", constraints=CONSTRAINTS):
    params = {"objective": "regression", "verbosity": -1, "num_threads": 2, "device_type": device}
    if constraints is not None:
        params.update(monotone_constraints=constraints, monotone_constraints_method=method)
    return params


def _train(params, data, rounds=30, **kwargs):
    return flc.train(params, flc.Dataset(*data), rounds, **kwargs)


def _assert_trees_break_the_constraints(booster):
    """Setting anew the constraints that the booster was trained with is refused."""
    copy = flc.Booster(model_str=booster.model_to_string())
    copy.reset_parameter({"monotone_constraints": [0] * len(CONSTRAINTS)})
    with pytest.raises(FalcataError, match=CONFLICT):
        copy.reset_parameter({"monotone_constraints": CONSTRAINTS})


def _legacy_violating_model(device, method, data):
    """Build a legacy model whose trees violate CONSTRAINTS while declaring CONSTRAINTS in its model text."""
    falling = _train(_params(device, constraints=[-1, 0, 0, 0]), (data[0], -data[1]), 10)
    header = "monotone_constraints=-1 0 0 0"
    param_line = "[monotone_constraints: -1,0,0,0]"
    text = falling.model_to_string()
    assert header in text
    assert param_line in text
    text = text.replace(header, "monotone_constraints=1 -1 0 0")
    text = text.replace(param_line, "[monotone_constraints: 1,-1,0,0]")
    text = text.replace("[monotone_constraints_method: intermediate]", f"[monotone_constraints_method: {method}]")
    return flc.Booster(model_str=text)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["intermediate", "advanced"])
def test_unchanged_constraints_are_not_refused(method, device, data):
    params = _params(device, method)
    legacy = _legacy_violating_model(device, method, data)
    _assert_trees_break_the_constraints(legacy)  # otherwise this test shows nothing
    schedule = flc.reset_parameter(learning_rate=lambda i: 0.1 * 0.99**i)

    assert _train(params, data, 5, init_model=legacy).num_trees() == 15
    assert _train(params, data, 5, init_model=flc.Booster(model_str=legacy.model_to_string())).num_trees() == 15
    assert _train(params, data, callbacks=[schedule]).num_trees() == 30
    history = flc.cv(params, flc.Dataset(*data), 30, nfold=2, stratified=False, callbacks=[schedule])
    assert len(history["valid l2-mean"]) == 30
    refitted = legacy.refit(*data)
    assert refitted.num_trees() == 10
    assert _train(params, data, 5, init_model=refitted).num_trees() == 15
    live = _train(params, data, 5, init_model=legacy, keep_training_booster=True)
    live.reset_parameter({"lambda_l2": 1.0})
    live.update()
    assert live.num_trees() == 16
    assert live.dump_model()["monotone_constraints"] == CONSTRAINTS


@pytest.mark.parametrize("device", DEVICES)
def test_changed_constraints_are_still_refused(device, data):
    first = _train(_params(device), data)
    # one entry flipped, the other unchanged
    with pytest.raises(FalcataError, match=r"violates monotone_constraints\[1\] = 1"):
        _train(_params(device, constraints=[1, 1, 0, 0]), data, 5, init_model=first)
    # one entry added to unchanged ones
    with pytest.raises(FalcataError, match=r"violates monotone_constraints\[2\] = 1"):
        _train(_params(device, constraints=[1, -1, 1, 0]), data, 5, init_model=first)
    live = _train(_params(device), data, keep_training_booster=True)
    with pytest.raises(FalcataError, match=r"violates monotone_constraints\[0\] = -1"):
        live.reset_parameter({"monotone_constraints": [-1, -1, 0, 0]})
    assert live.dump_model()["monotone_constraints"] == CONSTRAINTS
    # constraints for a model that was trained without any
    free = _train(_params(device, constraints=None), data)
    with pytest.raises(FalcataError, match=CONFLICT):
        _train(_params(device, constraints=[-1, 0, 0, 0]), data, 5, init_model=free)


@pytest.mark.parametrize("device", DEVICES)
def test_continuing_from_trees_that_break_an_unchanged_constraint_warns(device, data, capfd):
    params = {**_params(device), "verbosity": 0}
    message = "which the existing model was trained with"
    falling = _train(_params(device, constraints=[-1, 0, 0, 0]), (data[0], -data[1]), 5)
    # a header that does not fit the trees, as 1.4.0 wrote it after a reset of the constraints
    header = "monotone_constraints=-1 0 0 0"
    text = falling.model_to_string()
    assert header in text
    stale = flc.Booster(model_str=text.replace(header, "monotone_constraints=1 -1 0 0"))
    capfd.readouterr()
    assert _train(params, data, 5, init_model=stale).num_trees() == 10
    captured = capfd.readouterr()
    assert (captured.out + captured.err).count(message) == 1
    # a parameter schedule does not repeat it
    _train(params, data, 5, callbacks=[flc.reset_parameter(learning_rate=[0.1] * 5)])
    captured = capfd.readouterr()
    assert message not in captured.out + captured.err


def _breaks_a_constraint(model, X, constraints):
    grid = np.linspace(-3, 3, 40)
    for feature, direction in enumerate(constraints):
        if direction:
            rows = np.repeat(X[:100], len(grid), axis=0)
            rows[:, feature] = np.tile(grid, 100)
            if (np.diff(model.predict(rows).reshape(100, -1), axis=1) * direction).min() < -1e-9:
                return True
    return False


def _constrained_data(seed, num_noise_features=6):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(2000, 4 + num_noise_features))
    y = X[:, 0] + 0.5 * X[:, 1] * X[:, 2] + np.sin(2 * X[:, 3]) + 0.3 * rng.normal(size=2000)
    return X, y, [1, 1, -1, 1] + [0] * num_noise_features


@pytest.mark.parametrize("change_later", [False, True])
@pytest.mark.parametrize("method", ["intermediate", "advanced"])
def test_a_small_histogram_pool_keeps_the_constraints(method, change_later):
    """The methods revise the splits of older leaves; without their histograms the old, invalid splits stayed."""
    for seed in range(4):
        X, y, constraints = _constrained_data(seed)
        params = {
            "num_leaves": 31,
            "num_threads": 2,
            "device_type": "cpu",
            "verbosity": -1,
            "monotone_constraints": constraints,
            "histogram_pool_size": 0.1,
        }
        if change_later:
            model = flc.Booster({**params, "monotone_constraints_method": "basic"}, flc.Dataset(X, y))
            model.update()
            model.reset_parameter({"monotone_constraints_method": method})
            for _ in range(29):
                model.update()
        else:
            params["monotone_constraints_method"] = method
            model = flc.train(params, flc.Dataset(X, y), 30)
            unlimited = flc.train({**params, "histogram_pool_size": -1}, flc.Dataset(X, y), 30)
            np.testing.assert_array_equal(model.predict(X), unlimited.predict(X))
        assert not _breaks_a_constraint(model, X, constraints)


@pytest.mark.parametrize("method", ["intermediate", "advanced"])
def test_node_wise_feature_weights_keep_the_constraints(method):
    X, y, constraints = _constrained_data(0, num_noise_features=1020)
    params = {
        "num_leaves": 31,
        "num_threads": 4,
        "device_type": "cpu",
        "verbosity": -1,
        "monotone_constraints": constraints,
        "monotone_constraints_method": method,
        "split_select_weights": [1.0] * 4 + [0.001] * 1020,
        "feature_fraction_bynode": 1.0,
    }
    assert not _breaks_a_constraint(flc.train(params, flc.Dataset(X, y), 20), X, constraints)


def test_histogram_pool_size_can_be_reset_without_usable_features():
    params = {"num_leaves": 7, "device_type": "cpu", "verbosity": -1}
    booster = flc.Booster(params, flc.Dataset(np.ones((100, 2)), np.arange(100.0)))
    booster.reset_parameter({"histogram_pool_size": 2})
    booster.update()
    np.testing.assert_allclose(booster.predict(np.ones((1, 2))), [49.5])
