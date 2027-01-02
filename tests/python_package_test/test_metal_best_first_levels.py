# coding: utf-8
"""Leaf-wise trees that grow level by level on the GPU, and features with more than 256 bins as several GPU columns."""

from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _has_metal_predictor

pytestmark = pytest.mark.skipif(
    not _has_metal_predictor(),
    reason="Requires Apple Silicon Metal backend",
)


def _data(n: int = 20000, num_features: int = 10, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, num_features))
    y = X[:, 0] + X[:, 1] * X[:, 2] + np.sin(3 * X[:, 3]) + 0.3 * rng.standard_normal(n)
    return X, y


def _params(**extra: Any) -> Dict[str, Any]:
    return {"objective": "regression", "device_type": "metal", "verbosity": -1, "metric": "None", **extra}


def _splits(booster: flc.Booster) -> List[Tuple[Any, ...]]:
    """Every node in the order in which its split was made, so that the growth order is compared as well."""
    found = []
    for i, tree in enumerate(booster.dump_model()["tree_info"]):
        stack = [tree["tree_structure"]]
        while stack:
            node = stack.pop()
            if "split_feature" in node:
                found.append((i, node["split_index"], node["split_feature"], node["threshold"], node["internal_count"]))
                stack += [node["left_child"], node["right_child"]]
    return sorted(found)


@pytest.mark.parametrize(
    "extra",
    [
        {"num_leaves": 3},
        {"num_leaves": 31},
        {"num_leaves": 255},
        {"num_leaves": 40, "max_depth": 7},
        {"num_leaves": 31, "lambda_l1": 2.0},
        {"num_leaves": 31, "path_smooth": 5.0},
        {"num_leaves": 31, "bagging_fraction": 0.6, "bagging_freq": 1},
        {"num_leaves": 31, "feature_fraction": 0.5},
        {"num_leaves": 31, "max_bin": 1000},
    ],
    ids=str,
)
def test_first_tree_matches_cpu_split_by_split(extra: Dict[str, Any]) -> None:
    """A tree that always splits its best leaf has one right answer, including the order of its splits."""
    X, y = _data()
    grown = {}
    for device in ("cpu", "metal"):
        params = _params(**extra, device_type=device)
        grown[device] = _splits(flc.train(params, flc.Dataset(X, y, params=params), num_boost_round=1))
    assert grown["metal"] == grown["cpu"]


@pytest.mark.parametrize("rounds_on_gpu", ["0", "1"])
def test_deep_trees_get_enough_levels(monkeypatch: pytest.MonkeyPatch, rounds_on_gpu: str) -> None:
    """Trees deeper than the levels that are queued for the first ones."""
    monkeypatch.setenv("FALCATA_METAL_GPU_ROUNDS", rounds_on_gpu)
    X, y = _data(1000)
    grown = {}
    for device in ("cpu", "metal"):
        params = _params(device_type=device, num_leaves=31)
        grown[device] = flc.train(params, flc.Dataset(X, y, params=params), num_boost_round=60)
    depth = grown["metal"].trees_to_dataframe().groupby("tree_index")["node_depth"].max()
    assert depth.max() > 16
    errors = {d: np.mean((b.predict(X) - y) ** 2) for d, b in grown.items()}
    assert errors["metal"] == pytest.approx(errors["cpu"], rel=0.02)


def test_gains_that_grow_with_depth() -> None:
    """Parity of four bits: the first splits gain next to nothing and the last ones everything, so all keys tie."""
    rng = np.random.default_rng(3)
    X = rng.integers(0, 2, (30000, 12)).astype(np.float64)
    y = (X[:, :4].sum(axis=1) % 2) * 2 - 1 + 0.1 * rng.standard_normal(len(X))
    grown = {}
    for device in ("cpu", "metal"):
        params = _params(device_type=device, num_leaves=12, min_data_in_leaf=1)
        grown[device] = _splits(flc.train(params, flc.Dataset(X, y, params=params), num_boost_round=1))
    assert grown["metal"] == grown["cpu"]


def test_scores_of_leaves_that_were_grown_further() -> None:
    """Rows below a finished leaf get that leaf's output: the scores on the GPU equal the model's predictions."""
    X, y = _data()
    params = _params(num_leaves=20, metric="l2")
    evals: Dict[str, Any] = {}
    train = flc.Dataset(X, y, params=params)
    booster = flc.train(params, train, 25, valid_sets=[train], callbacks=[flc.record_evaluation(evals)])
    (history,) = evals.values()
    assert history["l2"][-1] == pytest.approx(np.mean((booster.predict(X) - y) ** 2), rel=1e-6)


@pytest.mark.parametrize("missing", [0.0, 0.2])
@pytest.mark.parametrize("extra", [{}, {"num_leaves": 64, "max_depth": 6}, {"lambda_l1": 1.0}], ids=str)
def test_many_bins_match_cpu(missing: float, extra: Dict[str, Any]) -> None:
    X, y = _data(40000)
    rng = np.random.default_rng(5)
    X[rng.random(X.shape) < missing] = np.nan
    error = {}
    for device in ("cpu", "metal"):
        params = _params(device_type=device, max_bin=2000, **extra)
        booster = flc.train(params, flc.Dataset(X[:30000], y[:30000], params=params), num_boost_round=30)
        error[device] = np.mean((booster.predict(X[30000:]) - y[30000:]) ** 2)
    assert error["metal"] == pytest.approx(error["cpu"], rel=0.01)


def test_many_bins_survive_a_switch_to_cpu_search() -> None:
    """extra_trees does not work with split columns, so turning it on takes them apart again."""
    X, y = _data(8000)
    params = _params(max_bin=1000)
    booster = flc.Booster(params, flc.Dataset(X, y, params=params))
    for _ in range(5):
        booster.update()
    before = np.mean((booster.predict(X) - y) ** 2)
    booster.reset_parameter({"extra_trees": True})
    for _ in range(20):
        booster.update()
    assert np.mean((booster.predict(X) - y) ** 2) < before
