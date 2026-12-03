# coding: utf-8
"""Bit-identity tests for fused 1024-row chunk min/max in lean FP64 multiclass softmax
(RegistersLean K <= 32 and WideLean K = 33..256) and single-pass register ConvertOutputCUDA (K <= 32)."""

import hashlib
import os

import numpy as np
import pytest

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _model_md5(params, X, y, rounds, *, weight=None, init_score=None):
    ds = flc.Dataset(X, label=y, weight=weight, init_score=init_score, params={"device_type": "cuda"})
    booster = flc.train(params, ds, num_boost_round=rounds)
    lines = [line for line in booster.model_to_string().splitlines() if "cuda_plan" not in line]
    return hashlib.md5("\n".join(lines).encode()).hexdigest()


@_REQUIRES_CUDA
@pytest.mark.parametrize("num_class", [3, 7, 10, 16, 32, 50, 100])
@pytest.mark.parametrize("quant_mode", ["stochastic", "fixedpoint"])
@pytest.mark.parametrize("num_grad_quant_bins", [16, 32])
def test_multiclass_lean_fused_minmax_matrix_cuda(num_class, quant_mode, num_grad_quant_bins):
    """Fused lean softmax min/max matches unfused and non-lean bit-for-bit across K=3..100,
    quant_mode in {stochastic, fixedpoint}, and num_grad_quant_bins in {16, 32}."""
    rows = 1025  # intentionally not divisible by 1024
    cols = 10
    rng = np.random.default_rng(1000 + num_class * 31 + num_grad_quant_bins)
    X = np.ascontiguousarray(rng.standard_normal((rows, cols)), dtype=np.float32)
    y = np.ascontiguousarray(rng.integers(0, num_class, size=rows), dtype=np.float32)
    params = {
        "device_type": "cuda",
        "objective": "multiclass",
        "num_class": num_class,
        "quant_mode": quant_mode,
        "num_grad_quant_bins": num_grad_quant_bins,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 5,
        "learning_rate": 0.15,
        "metric": "None",
        "verbosity": -1,
        "seed": 42,
    }
    rounds = 4 if num_class >= 50 else 6
    fused = _model_md5({**params, "cuda_plan": "auto"}, X, y, rounds=rounds)
    unfused = _model_md5({**params, "cuda_plan": "auto,grad_minmax_fuse:off"}, X, y, rounds=rounds)
    ref_nonlean = _model_md5(
        {**params, "cuda_plan": "auto,softmax_fp64_lean:off,grad_minmax_fuse:off"}, X, y, rounds=rounds
    )
    assert fused == unfused == ref_nonlean


@_REQUIRES_CUDA
@pytest.mark.parametrize("num_class", [7, 16, 32, 50])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("bagged", [False, True])
def test_multiclass_lean_fused_minmax_weighted_and_bagged_cuda(num_class, weighted, bagged):
    """Fused lean softmax min/max stays bit-identical across weighted/unweighted and bagged/unbagged."""
    rows = 2049  # 2 full 1024-row chunks + 1 tail row
    cols = 12
    rng = np.random.default_rng(2000 + num_class * 17 + int(weighted) * 3 + int(bagged))
    X = np.ascontiguousarray(rng.standard_normal((rows, cols)), dtype=np.float32)
    y = np.ascontiguousarray(rng.integers(0, num_class, size=rows), dtype=np.float32)
    weight = np.ascontiguousarray(rng.uniform(0.25, 3.0, size=rows), dtype=np.float32) if weighted else None
    params = {
        "device_type": "cuda",
        "objective": "multiclass",
        "num_class": num_class,
        "quant_mode": "stochastic",
        "num_grad_quant_bins": 16,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 5,
        "learning_rate": 0.2,
        "metric": "None",
        "verbosity": -1,
        "seed": 17,
    }
    if bagged:
        params["bagging_fraction"] = 0.7
        params["bagging_freq"] = 1
    fused = _model_md5({**params, "cuda_plan": "auto"}, X, y, rounds=5, weight=weight)
    unfused = _model_md5({**params, "cuda_plan": "auto,grad_minmax_fuse:off"}, X, y, rounds=5, weight=weight)
    assert fused == unfused


@_REQUIRES_CUDA
@pytest.mark.parametrize("num_data", [1, 33, 1023, 1024, 1025, 50000])
@pytest.mark.parametrize("num_class", [7, 32, 50])
def test_multiclass_lean_fused_minmax_chunk_boundaries_cuda(num_data, num_class):
    """Exact bit-identity across non-1024-divisible row counts (1, 33, 1023, 1024, 1025, 50000)
    covering RegistersLean (K=7, 32) and WideLean (K=50)."""
    if num_data == 50000 and num_class == 50:
        rounds = 2
    else:
        rounds = 3
    cols = 8
    rng = np.random.default_rng(3000 + num_data + num_class * 7)
    X = np.ascontiguousarray(rng.standard_normal((num_data, cols)), dtype=np.float32)
    y = np.ascontiguousarray(np.arange(num_data) % num_class, dtype=np.float32)
    params = {
        "device_type": "cuda",
        "objective": "multiclass",
        "num_class": num_class,
        "quant_mode": "stochastic",
        "num_grad_quant_bins": 16,
        "num_leaves": 7,
        "max_depth": 3,
        "min_data_in_leaf": 1,
        "min_data_in_bin": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "learning_rate": 0.2,
        "metric": "None",
        "verbosity": -1,
        "seed": 99,
    }
    fused = _model_md5({**params, "cuda_plan": "auto"}, X, y, rounds=rounds)
    unfused = _model_md5({**params, "cuda_plan": "auto,grad_minmax_fuse:off"}, X, y, rounds=rounds)
    assert fused == unfused


@_REQUIRES_CUDA
@pytest.mark.parametrize("num_class", [7, 16, 32, 50])
@pytest.mark.parametrize("weighted", [False, True])
def test_multiclass_lean_fused_minmax_extreme_logits_cuda(num_class, weighted):
    """Exercise mixed normal, Dekker FastTwoSum, subnormal, and extreme-cutoff fallback rows inside
    the same warp during quantized training with fused lean min/max."""
    rows, cols = 1025, 6
    rng = np.random.default_rng(4000 + num_class * 19 + int(weighted))
    X = np.ascontiguousarray(rng.standard_normal((rows, cols)), dtype=np.float32)
    y = np.ascontiguousarray(np.arange(rows) % num_class, dtype=np.float32)
    weight = np.ascontiguousarray(rng.uniform(0.5, 2.0, size=rows), dtype=np.float32) if weighted else None
    if weight is not None:
        weight[::32] = 0.0
        weight[1::32] = 1e-20

    init = np.zeros((rows, num_class), dtype=np.float64)
    for i in range(rows):
        kmax = i % num_class
        k2 = (kmax + 1) % num_class
        mode = i % 6
        if mode == 0:
            init[i, :] = rng.uniform(-5.0, 5.0, size=num_class)
        elif mode == 1:
            init[i, :] = -45.0
            init[i, kmax] = 15.0
        elif mode == 2:
            init[i, :] = -20.0
            init[i, kmax] = 5.0
        elif mode == 3:
            init[i, :] = -95.0
            init[i, kmax] = 5.0
        elif mode == 4:
            init[i, :] = -720.0
            init[i, kmax] = 5.0
        else:
            init[i, :] = -3.0
            init[i, kmax] = 4.0
            init[i, k2] = 4.0

    params = {
        "device_type": "cuda",
        "objective": "multiclass",
        "num_class": num_class,
        "quant_mode": "fixedpoint",
        "num_grad_quant_bins": 32,
        "num_leaves": 7,
        "max_depth": 3,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "learning_rate": 0.5,
        "boost_from_average": False,
        "metric": "None",
        "verbosity": -1,
        "seed": 7,
    }
    fused = _model_md5({**params, "cuda_plan": "auto"}, X, y, rounds=2, weight=weight, init_score=init)
    unfused = _model_md5(
        {**params, "cuda_plan": "auto,grad_minmax_fuse:off,softmax_fp64_lean:off"},
        X,
        y,
        rounds=2,
        weight=weight,
        init_score=init,
    )
    assert fused == unfused


@_REQUIRES_CUDA
@pytest.mark.parametrize("num_class", [3, 7, 10, 16, 32, 50])
def test_multiclass_convert_output_registers_bit_identical_cuda(num_class):
    """Single-pass register ConvertOutputCUDA (K <= 32) produces bit-identical CUDA multi_logloss
    and multi_error evaluations and predictions vs the 2-pass scratch kernel."""
    rng = np.random.default_rng(5000 + num_class)
    X_train = np.ascontiguousarray(rng.standard_normal((1200, 10)), dtype=np.float32)
    y_train = np.ascontiguousarray(rng.integers(0, num_class, size=1200), dtype=np.float32)
    X_val = np.ascontiguousarray(rng.standard_normal((2049, 10)), dtype=np.float32)
    y_val = np.ascontiguousarray(rng.integers(0, num_class, size=2049), dtype=np.float32)

    base_params = {
        "device_type": "cuda",
        "objective": "multiclass",
        "num_class": num_class,
        "quant_mode": "stochastic",
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.15,
        "metric": ["multi_logloss", "multi_error"],
        "verbosity": -1,
        "seed": 13,
    }

    eval_reg = {}
    ds_tr1 = flc.Dataset(X_train, label=y_train, params={"device_type": "cuda"})
    ds_va1 = flc.Dataset(X_val, label=y_val, reference=ds_tr1, params={"device_type": "cuda"})
    bst_reg = flc.train(
        {**base_params, "cuda_plan": "auto"},
        ds_tr1,
        num_boost_round=5,
        valid_sets=[ds_va1],
        callbacks=[flc.record_evaluation(eval_reg)],
    )

    eval_ref = {}
    ds_tr2 = flc.Dataset(X_train, label=y_train, params={"device_type": "cuda"})
    ds_va2 = flc.Dataset(X_val, label=y_val, reference=ds_tr2, params={"device_type": "cuda"})
    bst_ref = flc.train(
        {**base_params, "cuda_plan": "auto,softmax_registers:off"},
        ds_tr2,
        num_boost_round=5,
        valid_sets=[ds_va2],
        callbacks=[flc.record_evaluation(eval_ref)],
    )

    assert eval_reg == eval_ref
    np.testing.assert_array_equal(bst_reg.predict(X_val), bst_ref.predict(X_val))
