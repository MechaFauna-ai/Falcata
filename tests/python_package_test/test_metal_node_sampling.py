# coding: utf-8
"""feature_fraction_bynode drawn on the GPU (sample_node_features) for trees that grow there level by level."""

from typing import Any, Dict, List

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _has_metal_predictor

pytestmark = pytest.mark.skipif(
    not _has_metal_predictor(),
    reason="Requires Apple Silicon Metal backend",
)


def _nodes(tree: Dict[str, Any]) -> List[Dict[str, Any]]:
    found, stack = [], [tree["tree_structure"]]
    while stack:
        node = stack.pop()
        if "split_feature" in node:
            found.append(node)
            stack += [node["left_child"], node["right_child"]]
    return found


def _params(**extra: Any) -> Dict[str, Any]:
    return {
        "objective": "regression",
        "device_type": "metal",
        "max_depth": 6,
        "num_leaves": 64,
        "min_data_in_leaf": 1,
        "verbosity": -1,
        **extra,
    }


@pytest.mark.parametrize("num_features", [7, 40])
def test_single_feature_draws_are_uniform(num_features: int) -> None:
    """With one feature per node and only noise to fit, every feature is used equally often."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((4000, num_features))
    y = rng.standard_normal(4000)
    booster = flc.train(
        _params(feature_fraction_bynode=1.0 / num_features, learning_rate=0.01), flc.Dataset(X, y), num_boost_round=150
    )
    used = np.bincount(
        [n["split_feature"] for t in booster.dump_model()["tree_info"] for n in _nodes(t)], minlength=num_features
    )
    expected = used.sum() / num_features
    assert used.sum() > 5000
    chi2 = float(((used - expected) ** 2 / expected).sum())
    dof = num_features - 1
    assert chi2 < dof + 5.0 * np.sqrt(2.0 * dof)


@pytest.mark.parametrize("fraction", [0.1, 0.3, 0.5, 0.8, 0.95])
def test_best_feature_is_drawn_as_often_as_configured(fraction: float) -> None:
    """The root splits on the one informative feature exactly when it is among those drawn."""
    rng = np.random.default_rng(1)
    num_features, rounds = 20, 400
    X = rng.standard_normal((3000, num_features))
    y = 10.0 * (X[:, 13] > 0) + 0.01 * rng.standard_normal(3000)
    booster = flc.train(
        _params(feature_fraction_bynode=fraction, learning_rate=1e-4, max_depth=2, num_leaves=4),
        flc.Dataset(X, y),
        num_boost_round=rounds,
    )
    roots = [t["tree_structure"]["split_feature"] for t in booster.dump_model()["tree_info"]]
    share = np.mean([f == 13 for f in roots])
    assert abs(share - round(fraction * num_features) / num_features) < 5 * np.sqrt(fraction * (1 - fraction) / rounds)


@pytest.mark.parametrize("objective", ["regression", "multiclass"])
def test_random_forest_matches_cpu_quality(objective: str) -> None:
    rng = np.random.default_rng(2)
    X = rng.standard_normal((12000, 16))
    X[:, 3] = rng.integers(0, 9, len(X))
    signal = X[:, 0] + X[:, 1] * X[:, 2] + (X[:, 3] % 3) + 0.3 * rng.standard_normal(len(X))
    y = signal if objective == "regression" else np.digitize(signal, [0.0, 1.0, 2.0]).astype(float)
    params = _params(
        objective=objective,
        boosting="rf",
        bagging_fraction=0.632,
        bagging_freq=1,
        feature_fraction_bynode=0.25,
        max_depth=9,
        num_leaves=512,
        seed=3,
    )
    if objective == "multiclass":
        params["num_class"] = 4
    quality = {}
    models = {}
    for device in ("metal", "cpu", "metal_again"):
        booster = flc.train(
            {**params, "device_type": device.split("_")[0]},
            flc.Dataset(X[:8000], y[:8000], categorical_feature=[3]),
            num_boost_round=60,
        )
        p = booster.predict(X[8000:])
        quality[device] = (
            float(np.sqrt(np.mean((p - y[8000:]) ** 2)))
            if objective == "regression"
            else float(np.mean(p.argmax(axis=1) != y[8000:]))
        )
        models[device] = booster.model_to_string().split("\nparameters:")[0]
    assert models["metal"] == models["metal_again"]
    assert quality["metal"] < quality["cpu"] * 1.05
