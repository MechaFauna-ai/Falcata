# coding: utf-8
"""Tests verifying ineligible boosting types fail loudly under multi-GPU (num_gpu > 1)."""

import numpy as np
import pytest

import falcata as flc


@pytest.mark.parametrize(
    ("extra_params", "match"),
    [
        ({"boosting": "rf", "bagging_fraction": 0.8, "bagging_freq": 1}, "only supported with boosting=gbdt"),
        (
            {"boosting": "random_forest", "bagging_fraction": 0.8, "bagging_freq": 1},
            "only supported with boosting=gbdt",
        ),
        ({"boosting": "dart"}, "only supported with boosting=gbdt"),
        ({"boosting": "goss"}, "not supported with data_sample_strategy=goss"),
        ({"boosting": "gbdt", "data_sample_strategy": "goss"}, "not supported with data_sample_strategy=goss"),
    ],
)
def test_multigpu_ineligible_boosting_raises_loudly(extra_params, match):
    """rf, dart, and goss must raise FalcataError instead of silently downgrading to 1 GPU."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(64, 4)).astype(np.float32)
    y = (X[:, 0] + rng.normal(0, 0.1, size=64)).astype(np.float32)
    ds = flc.Dataset(X, y, params={"device_type": "cpu", "verbose": -1})

    params = {
        "device_type": "cuda",
        "num_gpu": 2,
        "objective": "regression",
        "verbose": -1,
        **extra_params,
    }
    with pytest.raises(flc.basic.FalcataError, match=match):
        flc.train(params, ds, num_boost_round=2)


def test_multigpu_cpu_device_still_allows_rf_and_dart():
    """Explicit device_type='cpu' ignores num_gpu and continues to train rf/dart cleanly."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(64, 4)).astype(np.float32)
    y = (X[:, 0] + rng.normal(0, 0.1, size=64)).astype(np.float32)
    ds = flc.Dataset(X, y, params={"device_type": "cpu", "verbose": -1})

    for extra in (
        {"boosting": "rf", "bagging_fraction": 0.8, "bagging_freq": 1},
        {"boosting": "dart"},
    ):
        m = flc.train(
            {"device_type": "cpu", "num_gpu": 2, "objective": "regression", "verbose": -1, **extra},
            ds,
            num_boost_round=3,
        )
        assert np.all(np.isfinite(m.predict(X)))
