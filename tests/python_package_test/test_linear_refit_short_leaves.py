"""Refit of linear trees when leaves get too few rows and the refit data lacks features of the model."""

import os
import pickle
import re

import numpy as np
import pytest

import falcata as flc

DEVICES = ["cpu", "cuda"] if os.environ.get("TASK") == "cuda" else ["cpu"]
N_FEATURES = 8


def _refit_case(seed, device):
    """Train a linear model, then refit it on a few rows in which some features are constant."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(400, N_FEATURES))
    y = 2 * X[:, 0] + X[:, 1] * X[:, 2] + X[:, 3]
    params = {
        "objective": "regression",
        "linear_tree": True,
        "num_leaves": 8,
        "min_data_in_leaf": 5,
        "device_type": device,
        "num_threads": 2,
        "verbose": -1,
    }
    model = flc.train(params, flc.Dataset(X, y), 5)
    rows = int(rng.integers(5, 60))
    constant = rng.choice(N_FEATURES, int(rng.integers(1, 7)), replace=False)
    X_new = X[:rows].copy()
    X_new[:, constant] = 0.0
    return X, model.refit(X_new, y[:rows]), set(constant.tolist())


def _leaves_from_text(model):
    """Read each tree's leaves from the text model as (constant, features, coefficients)."""
    trees = []
    for block in re.split(r"\nTree=\d+\n", model.model_to_string())[1:]:
        field = {key: value.split() for key, _, value in (line.partition("=") for line in block.splitlines())}
        counts = [int(v) for v in field["num_features"]]
        assert len(field["leaf_features"]) == len(field["leaf_coeff"]) == sum(counts)
        ends = np.cumsum(counts)
        trees.append(
            [
                (
                    float(field["leaf_const"][leaf]),
                    [int(v) for v in field["leaf_features"][end - count : end]],
                    [float(v) for v in field["leaf_coeff"][end - count : end]],
                )
                for leaf, (count, end) in enumerate(zip(counts, ends, strict=True))
            ]
        )
    return trees


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(12))
def test_refit_keeps_features_and_coefficients_together(seed, device, tmp_path):
    """The refitted Booster predicts what its saved model says, in memory and after each round trip."""
    X, refitted, constant = _refit_case(seed, device)
    pred = refitted.predict(X, device="cpu")

    trees = _leaves_from_text(refitted)
    leaf_index = refitted.predict(X, pred_leaf=True, device="cpu")
    expected = np.zeros(len(X))
    for t, leaves in enumerate(trees):
        for row, leaf in enumerate(leaf_index[:, t]):
            const, features, coefficients = leaves[int(leaf)]
            expected[row] += const + sum(c * X[row, f] for f, c in zip(features, coefficients, strict=True))
    np.testing.assert_allclose(pred, expected, rtol=0, atol=1e-9)
    # a feature that is constant in the refit data has no column there, so no leaf can keep it
    assert not constant & {f for leaves in trees for _, features, _ in leaves for f in features}

    text, falb = tmp_path / "model.txt", tmp_path / "model.falb"
    refitted.save_model(text)
    refitted.save_model(falb)
    for loaded in (flc.Booster(model_file=text), flc.Booster(model_file=falb), pickle.loads(pickle.dumps(refitted))):
        np.testing.assert_allclose(loaded.predict(X, device="cpu"), pred, rtol=0, atol=1e-9)
    if device == "cuda":
        np.testing.assert_allclose(refitted.predict(X, device="cuda"), pred, rtol=0, atol=1e-5)
