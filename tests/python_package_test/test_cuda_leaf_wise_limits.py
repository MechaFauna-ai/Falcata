# coding: utf-8
"""Leaf-wise growth on CUDA: equal gains and very large trees."""

import os

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


@pytest.mark.parametrize("cuda_plan", ["auto", "auto,device_tree:off", "auto,hybrid:off"])
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
def test_equal_gains_split_the_lowest_leaf_as_on_cpu(cuda_plan, quant_mode):
    """The last split has two candidates of the same gain, on leaves 1 and 2: the CPU takes leaf 1."""
    X = np.repeat(np.arange(1.0, 6.0), 128)[:, None]
    y = np.repeat([-8.0, -3.0, -1.0, 5.0, 7.0], 128)
    params = {
        "objective": "regression",
        "num_leaves": 4,
        "min_data_in_leaf": 1,
        "min_data_in_bin": 1,
        "deterministic": True,
        "verbosity": -1,
    }
    cpu = flc.train({**params, "device_type": "cpu"}, flc.Dataset(X, label=y), 1)
    cuda_params = {**params, "device_type": "cuda", "cuda_plan": cuda_plan, "quant_mode": quant_mode}
    cuda = flc.train(cuda_params, flc.Dataset(X, label=y), 1)
    np.testing.assert_allclose(cuda.predict(X[::128]), cpu.predict(X[::128]), rtol=1e-5)


@pytest.mark.parametrize("num_leaves", [8191, 10_000, 16_384, 65_535, 65_536, 100_000])
@pytest.mark.parametrize("cuda_plan", ["auto", "auto,device_tree:off"])
def test_large_trees_grow_to_their_budget(num_leaves, cuda_plan):
    """A level of 4096 leaves with more than 2048 splits stopped the training, as did 65,536 leaves."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400_000, 10)).astype(np.float32)
    y = X[:, 0] * X[:, 1] + rng.normal(size=len(X))
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "cuda_plan": cuda_plan,
        "num_leaves": num_leaves,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "quant_mode": "fixedpoint",
        "verbosity": -1,
    }
    booster = flc.train(params, flc.Dataset(X, label=y), 2, keep_training_booster=True)
    grown = [int(s.split("=")[1]) for s in booster.model_to_string().splitlines() if s.startswith("num_leaves=")]
    assert grown == [num_leaves] * 2
    # the row -> leaf map of the training rows and the tree agree
    assert booster.eval_train()[0][2] == pytest.approx(np.mean((booster.predict(X) - y) ** 2), rel=1e-5)
