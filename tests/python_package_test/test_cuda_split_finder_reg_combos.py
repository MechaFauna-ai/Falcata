"""CUDA split-finder parity tests for combined regularization / extra_trees / fp32 paths.

Covers runtime-dispatched combinations in the collapsed USE_SPECIAL (extra_trees, lambda_l1,
path_smooth) leaf split finder and USE_REG (lambda_l1, path_smooth) level split finder,
including mixed numerical/categorical features, NaNs, quantized and non-quantized modes, and
cuda_precision=fp32.
"""

from os import getenv

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(getenv("TASK", "") != "cuda", reason="CUDA-only regression test")


def _make_mixed_data(seed=42, n=2500):
    rng = np.random.default_rng(seed)
    x_num = rng.standard_normal((n, 10)).astype(np.float32)
    x_num[rng.random((n, 10)) < 0.08] = np.nan
    x_cat = rng.integers(0, 6, size=(n, 2)).astype(np.float32)
    X = np.hstack([x_num, x_cat])
    y = (
        0.8 * np.nan_to_num(x_num[:, 0])
        - 0.5 * np.nan_to_num(x_num[:, 1])
        + 0.4 * (x_cat[:, 0] == 2)
        - 0.3 * (x_cat[:, 1] >= 4)
        + 0.25 * rng.standard_normal(n)
    ).astype(np.float32)
    return X, y, [10, 11]


@pytest.mark.parametrize("lambda_l1", [0.0, 1.5])
@pytest.mark.parametrize("path_smooth", [0.0, 10.0])
@pytest.mark.parametrize("max_delta_step", [0.0, 0.5])
def test_cuda_nonquant_reg_combos_match_cpu(lambda_l1, path_smooth, max_delta_step):
    X, y, cat = _make_mixed_data(seed=11)
    base = {
        "objective": "regression",
        "num_leaves": 15,
        "learning_rate": 0.2,
        "lambda_l1": lambda_l1,
        "lambda_l2": 1.0,
        "path_smooth": path_smooth,
        "max_delta_step": max_delta_step,
        "quant_mode": "none",
        "deterministic": True,
        "seed": 7,
        "verbose": -1,
    }
    p_cpu = {**base, "device_type": "cpu", "num_threads": 1}
    p_gpu = {**base, "device_type": "cuda"}
    m_cpu = flc.train(p_cpu, flc.Dataset(X, y, categorical_feature=cat, params=p_cpu), num_boost_round=6)
    m_gpu = flc.train(p_gpu, flc.Dataset(X, y, categorical_feature=cat, params=p_gpu), num_boost_round=6)
    pred_cpu = m_cpu.predict(X)
    pred_gpu = m_gpu.predict(X)
    mse_cpu = float(np.mean((pred_cpu - y) ** 2))
    mse_gpu = float(np.mean((pred_gpu - y) ** 2))
    assert np.all(np.isfinite(pred_gpu))
    assert abs(mse_gpu - mse_cpu) < 5e-3
    if max_delta_step == 0.0:
        np.testing.assert_allclose(pred_gpu, pred_cpu, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint", "stochastic"])
@pytest.mark.parametrize(("lambda_l1", "path_smooth"), [(1.5, 0.0), (0.0, 10.0), (1.5, 10.0)])
@pytest.mark.parametrize("cuda_precision", ["fp64", "fp32"])
def test_cuda_extra_trees_and_fp32_with_reg_combos(quant_mode, lambda_l1, path_smooth, cuda_precision):
    X, y, cat = _make_mixed_data(seed=23)
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "num_leaves": 15,
        "learning_rate": 0.2,
        "extra_trees": True,
        "lambda_l1": lambda_l1,
        "lambda_l2": 1.0,
        "path_smooth": path_smooth,
        "quant_mode": quant_mode,
        "cuda_precision": cuda_precision,
        "deterministic": True,
        "seed": 19,
        "verbose": -1,
    }
    ds = flc.Dataset(X, y, categorical_feature=cat, params=params).construct()
    m1 = flc.train(params, ds, num_boost_round=8)
    m2 = flc.train(params, ds, num_boost_round=8)
    pred1 = m1.predict(X)
    pred2 = m2.predict(X)
    assert np.all(np.isfinite(pred1))
    np.testing.assert_array_equal(pred1, pred2)
    mse = float(np.mean((pred1 - y) ** 2))
    var = float(np.var(y))
    assert mse < 0.7 * var


@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
@pytest.mark.parametrize(("lambda_l1", "path_smooth"), [(1.5, 0.0), (0.0, 10.0), (1.5, 10.0)])
def test_cuda_fp32_reg_combos_close_to_fp64(quant_mode, lambda_l1, path_smooth):
    X, y, cat = _make_mixed_data(seed=37)
    base = {
        "objective": "regression",
        "device_type": "cuda",
        "num_leaves": 15,
        "learning_rate": 0.2,
        "lambda_l1": lambda_l1,
        "lambda_l2": 1.0,
        "path_smooth": path_smooth,
        "quant_mode": quant_mode,
        "deterministic": True,
        "seed": 5,
        "verbose": -1,
    }
    p64 = {**base, "cuda_precision": "fp64"}
    p32 = {**base, "cuda_precision": "fp32"}
    ds = flc.Dataset(X, y, categorical_feature=cat, params=p64).construct()
    m64 = flc.train(p64, ds, num_boost_round=8)
    m32 = flc.train(p32, ds, num_boost_round=8)
    pred64 = m64.predict(X)
    pred32 = m32.predict(X)
    assert np.all(np.isfinite(pred32))
    mse64 = float(np.mean((pred64 - y) ** 2))
    mse32 = float(np.mean((pred32 - y) ** 2))
    assert abs(mse32 - mse64) < 5e-3
