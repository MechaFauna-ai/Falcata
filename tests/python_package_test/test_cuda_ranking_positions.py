"""Positions in learning to rank: supported natively on both CPU and CUDA with parity."""

import numpy as np
import pytest

import falcata as flc

from .utils import BuildInfo


def _ranking_data():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(200, 4))
    y = np.clip(np.round(x[:, 0] + 1), 0, 3)
    position = np.tile(np.arange(20), 10)
    return x, y, position


@pytest.mark.parametrize("objective", ["lambdarank", "rank_xendcg"])
def test_positions_train_on_the_cpu(objective):
    x, y, position = _ranking_data()
    params = {"device_type": "cpu", "objective": objective, "verbose": -1, "min_data_in_leaf": 5, "num_leaves": 7}
    booster = flc.train(params, flc.Dataset(x, y, group=[20] * 10, position=position), num_boost_round=3)
    assert np.all(np.isfinite(booster.predict(x)))


@pytest.mark.skipif(not BuildInfo.has_cuda, reason="the CUDA ranking objectives exist only in CUDA builds")
@pytest.mark.parametrize("objective", ["lambdarank", "rank_xendcg"])
@pytest.mark.parametrize("weighted", [False, True])
def test_positions_match_cpu_on_the_gpu(objective, weighted):
    x, y, position = _ranking_data()
    weights = np.linspace(0.5, 2.0, len(y)) if weighted else None
    base = {
        "objective": objective,
        "verbose": -1,
        "min_data_in_leaf": 5,
        "num_leaves": 7,
        "deterministic": True,
        "seed": 7,
    }
    cpu_booster = flc.train(
        {**base, "device_type": "cpu"},
        flc.Dataset(x, y, group=[20] * 10, position=position, weight=weights),
        num_boost_round=6,
    )
    gpu_booster = flc.train(
        {**base, "device_type": "cuda", "quant_mode": "none"},
        flc.Dataset(x, y, group=[20] * 10, position=position, weight=weights, params={"device_type": "cuda"}),
        num_boost_round=6,
    )
    np.testing.assert_allclose(gpu_booster.predict(x), cpu_booster.predict(x), rtol=1e-5, atol=1e-5)
