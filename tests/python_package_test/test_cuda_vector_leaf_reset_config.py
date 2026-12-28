# coding: utf-8
"""Regression tests for CUDA vector-leaf multi-regression with reset_parameter (#755)."""

import os

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _make_data(n=4000, seed=7):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 10))
    y = np.stack([x[:, 0], x[:, 1] - x[:, 2], x[:, 3] * 2.0], axis=1)
    return x, y


@pytest.mark.parametrize("quant_mode", ["fixedpoint", "stochastic", "none"])
def test_vector_leaf_reset_bagging_fraction_cuda(quant_mode):
    x, y = _make_data(n=6000)
    params = {
        "device_type": "cuda",
        "objective": "multi_regression",
        "num_class": 3,
        "tree_mode": "vector_leaf",
        "use_quantized_grad": quant_mode != "none",
        "quant_mode": quant_mode,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "deterministic": True,
        "verbose": -1,
    }
    booster = flc.train(
        params,
        flc.Dataset(x, y),
        num_boost_round=12,
        callbacks=[flc.reset_parameter(bagging_fraction=lambda i: 0.5 if i % 2 else 0.9)],
        keep_training_booster=True,
    )
    preds = booster.predict(x)
    assert preds.shape == y.shape
    assert np.isfinite(preds).all()
    assert booster.current_iteration() == 12
    eval_rmse = next(v for _, name, v, _ in booster.eval_train() if name == "multi_rmse")
    true_rmse = float(np.sqrt(np.mean((y - preds) ** 2)))
    np.testing.assert_allclose(eval_rmse, true_rmse, rtol=1e-5)


def test_vector_leaf_reset_num_leaves_and_bagging_off_cuda():
    x, y = _make_data(n=3000)
    params = {
        "device_type": "cuda",
        "objective": "multi_regression",
        "num_class": 3,
        "tree_mode": "vector_leaf",
        "num_leaves": 15,
        "quant_mode": "fixedpoint",
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "deterministic": True,
        "verbose": -1,
    }
    booster = flc.train(
        params,
        flc.Dataset(x, y, free_raw_data=False),
        num_boost_round=4,
        keep_training_booster=True,
    )
    booster.reset_parameter({"num_leaves": 31, "bagging_fraction": 1.0, "bagging_freq": 0})
    for _ in range(4):
        booster.update()
    preds = booster.predict(x)
    assert preds.shape == y.shape
    assert np.isfinite(preds).all()
    eval_rmse = next(v for _, name, v, _ in booster.eval_train() if name == "multi_rmse")
    true_rmse = float(np.sqrt(np.mean((y - preds) ** 2)))
    np.testing.assert_allclose(eval_rmse, true_rmse, rtol=1e-5)


def test_vector_leaf_reset_categorical_after_level_growth_cuda():
    rng = np.random.default_rng(11)
    n = 3000
    x = np.column_stack([rng.integers(0, 12, n).astype(float), rng.standard_normal((n, 6))])
    y = np.stack([(x[:, 0] % 4) + x[:, 1], x[:, 2] - x[:, 3], x[:, 4] * 1.5], axis=1)
    params = {
        "device_type": "cuda",
        "objective": "multi_regression",
        "num_class": 3,
        "tree_mode": "vector_leaf",
        "quant_mode": "none",
        "num_leaves": 31,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "deterministic": True,
        "verbose": -1,
    }
    booster = flc.train(
        params,
        flc.Dataset(x, y, categorical_feature=[0]),
        num_boost_round=8,
        callbacks=[flc.reset_parameter(bagging_fraction=lambda i: 0.6 if i % 2 else 0.9)],
        keep_training_booster=True,
    )
    preds = booster.predict(x)
    assert preds.shape == y.shape
    assert np.isfinite(preds).all()
    eval_rmse = next(v for _, name, v, _ in booster.eval_train() if name == "multi_rmse")
    true_rmse = float(np.sqrt(np.mean((y - preds) ** 2)))
    np.testing.assert_allclose(eval_rmse, true_rmse, rtol=1e-5)


def test_vector_leaf_reset_rejects_unsupported_param_cuda():
    x, y = _make_data(n=2000)
    params = {
        "device_type": "cuda",
        "objective": "multi_regression",
        "num_class": 3,
        "tree_mode": "vector_leaf",
        "quant_mode": "fixedpoint",
        "verbose": -1,
    }
    booster = flc.train(
        params,
        flc.Dataset(x, y, free_raw_data=False),
        num_boost_round=2,
        keep_training_booster=True,
    )
    with pytest.raises(flc.basic.FalcataError, match="feature_groups"):
        booster.reset_parameter({"feature_groups": [0] + [1] * (x.shape[1] - 1)})
    # renewing the leaves can be switched on between trees
    booster.reset_parameter({"quant_train_renew_leaf": True})
    booster.update()
    np.testing.assert_allclose(booster._Booster__inner_predict(data_idx=0), booster.predict(x), rtol=1e-4, atol=1e-4)
