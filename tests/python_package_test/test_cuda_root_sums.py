# coding: utf-8
"""cuda_plan key root_sums_warp: the non-quantized root sums keep the block kernel's order of fp64 additions."""

import os

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


# chunks hold 1024 rows and blocks eight chunks: partial 32-row groups, chunks and blocks
@pytest.mark.parametrize("num_rows", [1000, 1024, 1025, 9 * 1024 + 33, 70001])
@pytest.mark.parametrize("bagging", [False, True])
def test_nonquant_root_sums_are_bit_identical_cuda(num_rows, bagging):
    rng = np.random.default_rng(num_rows)
    X = rng.normal(size=(num_rows, 6)).astype(np.float32)
    # weights over 12 orders of magnitude: the fp64 sums round, so another order of additions shows
    weight = np.exp(rng.uniform(-14, 14, num_rows)).astype(np.float32)
    y = X[:, 0] * X[:, 1] + rng.normal(size=num_rows)
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "quant_mode": "none",
        "num_leaves": 15,
        "verbose": -1,
        "seed": 3,
    }
    if bagging:
        params.update(bagging_fraction=0.6, bagging_freq=1)
    models = []
    for value in ("on", "off"):
        p = {**params, "cuda_plan": f"auto,nonquant_deterministic:on,root_sums_warp:{value}"}
        booster = flc.train(p, flc.Dataset(X, label=y, weight=weight, params=p), num_boost_round=5)
        models.append(booster.model_to_string().split("\nparameters:")[0])
    assert models[0] == models[1]
