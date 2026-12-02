# coding: utf-8
"""Bit-identical model parity tests for CUDA ballot-bitmask bagging and pinned readback."""

import hashlib
import os

import numpy as np
import pytest

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _model_md5(params, X, y, rounds):
    ds = flc.Dataset(X, label=y, params=params)
    booster = flc.train(params, ds, num_boost_round=rounds)
    lines = [line for line in booster.model_to_string().splitlines() if "cuda_plan" not in line]
    return hashlib.md5("\n".join(lines).encode()).hexdigest()


@_REQUIRES_CUDA
@pytest.mark.parametrize("bagging_fraction", [0.1, 0.5, 0.8, 0.99])
@pytest.mark.parametrize("seed", [3, 42])
def test_cuda_bagging_fractions_and_readback_modes_bit_identical(bagging_fraction, seed):
    rng = np.random.default_rng(seed)
    n, f = 10000, 12
    X = rng.standard_normal((n, f)).astype(np.float32)
    y = (0.8 * X[:, 0] - 0.5 * X[:, 1] + 0.3 * rng.standard_normal(n)).astype(np.float32)
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "num_leaves": 31,
        "min_data_in_leaf": 5,
        "bagging_fraction": bagging_fraction,
        "bagging_freq": 1,
        "use_quantized_grad": True,
        "verbosity": -1,
        "seed": seed,
        "bagging_seed": seed + 17,
    }
    ref = _model_md5({**params, "cuda_plan": "auto,bagging_fused_scan:off"}, X, y, rounds=12)
    assert _model_md5({**params, "cuda_plan": "auto"}, X, y, rounds=12) == ref
    assert _model_md5({**params, "cuda_plan": "auto,readback_kernel:off"}, X, y, rounds=12) == ref


@_REQUIRES_CUDA
@pytest.mark.parametrize("n", [1, 31, 32, 33, 1023, 1024, 1025, 100000])
def test_cuda_bagging_edge_row_counts_bit_identical(n):
    rng = np.random.default_rng(100 + n)
    X = rng.standard_normal((n, 6)).astype(np.float32)
    y = (X[:, 0] - 0.5 * X[:, 1] + 0.2 * rng.standard_normal(n)).astype(np.float32)
    # n=1 with bagging_fraction=0.5 can draw an empty bag (0 rows); 0.99 still runs CUDABaggingSample while keeping row 0.
    frac = 0.99 if n == 1 else 0.5
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "num_leaves": 15,
        "min_data_in_leaf": 1,
        "min_data_in_bin": 1,
        "bagging_fraction": frac,
        "bagging_freq": 1,
        "use_quantized_grad": True,
        "verbosity": -1,
        "seed": 11,
        "bagging_seed": 29,
    }
    rounds = 6 if n >= 100000 else 10
    ref = _model_md5({**params, "cuda_plan": "auto,bagging_fused_scan:off"}, X, y, rounds=rounds)
    assert _model_md5({**params, "cuda_plan": "auto"}, X, y, rounds=rounds) == ref
    assert _model_md5({**params, "cuda_plan": "auto,readback_kernel:off"}, X, y, rounds=rounds) == ref


@_REQUIRES_CUDA
@pytest.mark.parametrize("bagging_fraction", [0.5, 0.632, 0.8])
def test_cuda_bagging_rf_forest_trainer_bit_identical(bagging_fraction):
    rng = np.random.default_rng(2026)
    n, f = 20000, 12
    X = rng.standard_normal((n, f)).astype(np.float32)
    y = (0.6 * X[:, 0] + 0.4 * X[:, 1] * X[:, 2] + 0.3 * rng.standard_normal(n)).astype(np.float32)
    params = {
        "device_type": "cuda",
        "boosting_type": "rf",
        "objective": "regression",
        "num_leaves": 31,
        "bagging_fraction": bagging_fraction,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "verbosity": -1,
        "seed": 7,
        "bagging_seed": 19,
    }
    ref = _model_md5({**params, "cuda_plan": "auto,bagging_fused_scan:off"}, X, y, rounds=16)
    assert _model_md5({**params, "cuda_plan": "auto"}, X, y, rounds=16) == ref
    assert _model_md5({**params, "cuda_plan": "auto,readback_kernel:off"}, X, y, rounds=16) == ref


@_REQUIRES_CUDA
def test_cuda_balanced_bagging_host_fallback_no_regression():
    """Balanced bagging keeps the host sampling path on CUDA; verify it stays bit-identical across plan flags."""
    rng = np.random.default_rng(77)
    n, f = 8000, 10
    X = rng.standard_normal((n, f)).astype(np.float32)
    y = ((X[:, 0] + 0.5 * X[:, 1] + 0.3 * rng.standard_normal(n)) > 1.0).astype(np.float32)
    params = {
        "device_type": "cuda",
        "objective": "binary",
        "num_leaves": 31,
        "pos_bagging_fraction": 0.8,
        "neg_bagging_fraction": 0.3,
        "bagging_freq": 1,
        "verbosity": -1,
        "seed": 5,
        "bagging_seed": 13,
    }
    ref = _model_md5({**params, "cuda_plan": "auto,bagging_fused_scan:off"}, X, y, rounds=10)
    assert _model_md5({**params, "cuda_plan": "auto"}, X, y, rounds=10) == ref
    assert _model_md5({**params, "cuda_plan": "auto,readback_kernel:off"}, X, y, rounds=10) == ref
