# coding: utf-8
"""Tests verifying ineligible boosting types fail loudly under multi-GPU (num_gpu > 1)."""

import os

import numpy as np
import pytest

import falcata as flc


def _train_expect_multigpu_error(params, ds, match):
    """Run flc.train expecting the multi-GPU guard error; skip on driverless CUDA builds."""
    with pytest.raises(flc.basic.FalcataError, match=f"({match}|needs the NVIDIA driver|libcuda)") as exc_info:
        flc.train(params, ds, num_boost_round=2)
    msg = str(exc_info.value)
    if "needs the NVIDIA driver" in msg or "libcuda" in msg.lower():
        pytest.skip(f"CUDA driver not available on this host: {msg}")
    assert match in msg, f"Expected {match!r} in error message, got: {msg!r}"


@pytest.mark.parametrize(
    ("extra_params", "match"),
    [
        ({"boosting": "rf", "bagging_fraction": 0.8, "bagging_freq": 1}, "only supported with boosting=gbdt"),
        (
            {"boosting": "random_forest", "bagging_fraction": 0.8, "bagging_freq": 1},
            "only supported with boosting=gbdt",
        ),
        (
            {"boosting": "rf", "tree_learner": "feature", "bagging_fraction": 0.8, "bagging_freq": 1},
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
    _train_expect_multigpu_error(params, ds, match)


@pytest.mark.parametrize(
    "extra",
    [
        {"boosting": "rf", "bagging_fraction": 0.8, "bagging_freq": 1},
        {"boosting": "dart"},
        {"boosting": "gbdt", "data_sample_strategy": "goss"},
    ],
)
def test_multigpu_cpu_device_still_allows_rf_dart_and_goss(extra):
    """Explicit device_type='cpu' ignores num_gpu and continues to train rf/dart/goss cleanly."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(64, 4)).astype(np.float32)
    y = (X[:, 0] + rng.normal(0, 0.1, size=64)).astype(np.float32)
    ds = flc.Dataset(X, y, params={"device_type": "cpu", "verbose": -1})

    m = flc.train(
        {"device_type": "cpu", "num_gpu": 2, "objective": "regression", "verbose": -1, **extra},
        ds,
        num_boost_round=3,
    )
    assert np.all(np.isfinite(m.predict(X)))


@pytest.mark.skipif(os.environ.get("TASK") != "cuda", reason="CUDA reset test requires TASK=cuda")
def test_multigpu_reset_parameter_on_rf_raises_and_stays_usable():
    """reset_parameter({'num_gpu': 2}) on a single-GPU CUDA rf Booster fails cleanly and keeps training."""
    rng = np.random.default_rng(13)
    X = rng.normal(size=(64, 4)).astype(np.float32)
    y = (X[:, 0] + rng.normal(0, 0.1, size=64)).astype(np.float32)
    ds = flc.Dataset(X, y, params={"device_type": "cuda", "verbose": -1})

    bst = flc.Booster(
        {
            "device_type": "cuda",
            "num_gpu": 1,
            "boosting": "rf",
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "objective": "regression",
            "verbose": -1,
        },
        ds,
    )
    bst.update()
    with pytest.raises(flc.basic.FalcataError, match="only supported with boosting=gbdt"):
        bst.reset_parameter({"num_gpu": 2})
    bst.update()
    assert bst.current_iteration() == 2
    assert np.all(np.isfinite(bst.predict(X)))
