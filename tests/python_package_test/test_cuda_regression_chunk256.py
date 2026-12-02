# coding: utf-8
"""Bit-identity tests for CUDA regression objectives upgraded to Chunk256 + fused min/max + certified lean Fair.

Covers all 6 upgraded objectives:
  - poisson (Chunk256 + grad_minmax_fuse + gradient_fp64_lean)
  - fair (Chunk256 + grad_minmax_fuse + certified lean Fair)
  - multi_regression (Chunk256 + grad_minmax_fuse + const_hess_no_write, T in {2, 4, 8, 16},
    both tree_mode="vector_leaf" and tree_mode="scalar")
  - regression_l1 (Chunk256 + grad_minmax_fuse + const_hess_no_write)
  - huber (Chunk256 + grad_minmax_fuse + const_hess_no_write)
  - quantile (Chunk256 + grad_minmax_fuse + const_hess_no_write)

Verifies exact model_to_string() MD5 and bit-for-bit prediction equality across quantized
(stochastic & fixedpoint, grad_minmax_fuse:on/off) and non-quantized deterministic modes,
weighted & unweighted, bagged & unbagged, non-1024-multiple row counts (1, 33, 1023, 1024,
1025, 100000), and extreme/boundary Fair & Poisson regimes.
"""

import hashlib
import os

import numpy as np
import pytest

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _strip_plan_md5(model_str: str) -> str:
    lines = [line for line in model_str.splitlines() if "cuda_plan" not in line]
    return hashlib.md5("\n".join(lines).encode()).hexdigest()


def _train_and_digest(params, X, y, rounds, *, weight=None, init_score=None):
    ds = flc.Dataset(X, label=y, weight=weight, init_score=init_score, params=params)
    booster = flc.train(params, ds, num_boost_round=rounds)
    return _strip_plan_md5(booster.model_to_string()), booster.predict(X)


def _make_dataset(n, f, objective, seed=101, num_targets=1):
    rng = np.random.default_rng(seed)
    X = np.ascontiguousarray(rng.standard_normal((n, f)), dtype=np.float32)
    signal = 0.8 * X[:, 0] - 0.6 * X[:, 1] + 0.3 * X[:, 2] ** 2
    if objective == "poisson":
        rate = np.exp(np.clip(0.35 * signal, -3.0, 3.0))
        y = np.ascontiguousarray(rng.poisson(rate).astype(np.float32))
        if np.sum(y) == 0:
            y[0] = 1.0
    elif objective == "multi_regression":
        cols = []
        for t in range(num_targets):
            w0 = 0.5 + 0.25 * (t + 1)
            w1 = -0.3 * ((t % 3) + 1)
            scale = 10.0 ** ((t % 3) - 1)  # vary target scales across orders of magnitude
            yt = scale * (w0 * X[:, t % f] + w1 * X[:, (t + 1) % f] + 0.2 * rng.standard_normal(n))
            cols.append(yt.astype(np.float32))
        y = np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)
    else:
        y = np.ascontiguousarray(signal + 0.5 * rng.standard_normal(n), dtype=np.float32)
    weight = np.ascontiguousarray(rng.uniform(0.3, 2.7, size=n), dtype=np.float32)
    return X, y, weight


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    "objective",
    ["poisson", "fair", "regression_l1", "huber", "quantile"],
)
@pytest.mark.parametrize("quant_mode", ["stochastic", "fixedpoint", "none"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("bagged", [False, True])
def test_scalar_regression_objectives_chunk256_bit_identical_cuda(objective, quant_mode, weighted, bagged):
    X, y, weight = _make_dataset(3500, 12, objective, seed=2026)
    base_plan = "auto" if quant_mode != "none" else "auto,nonquant_deterministic:on"
    params = {
        "device_type": "cuda",
        "objective": objective,
        "quant_mode": quant_mode,
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "seed": 42,
        "metric": "None",
        "verbosity": -1,
    }
    if bagged:
        params.update({"bagging_fraction": 0.7, "bagging_freq": 1})
    w = weight if weighted else None

    off_plan = f"{base_plan},grad_minmax_fuse:off,gradient_fp64_lean:off,const_hess_no_write:off"
    md5_off, pred_off = _train_and_digest({**params, "cuda_plan": off_plan}, X, y, rounds=12, weight=w)
    md5_on, pred_on = _train_and_digest({**params, "cuda_plan": base_plan}, X, y, rounds=12, weight=w)
    assert md5_on == md5_off
    assert np.array_equal(pred_on, pred_off)


@_REQUIRES_CUDA
@pytest.mark.parametrize("num_targets", [2, 4, 8, 16])
@pytest.mark.parametrize("tree_mode", ["vector_leaf", "scalar"])
@pytest.mark.parametrize("quant_mode", ["stochastic", "fixedpoint", "none"])
@pytest.mark.parametrize("weighted", [False, True])
def test_multi_regression_chunk256_fuse_bit_identical_cuda(num_targets, tree_mode, quant_mode, weighted):
    # Use non-1024-multiple row count to exercise tail chunks across all T planes.
    X, y, weight = _make_dataset(2500, 16, "multi_regression", seed=303 + num_targets, num_targets=num_targets)
    base_plan = "auto" if quant_mode != "none" else "auto,nonquant_deterministic:on"
    params = {
        "device_type": "cuda",
        "objective": "multi_regression",
        "num_class": num_targets,
        "tree_mode": tree_mode,
        "quant_mode": quant_mode,
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "seed": 19,
        "metric": "None",
        "verbosity": -1,
    }
    w = weight if weighted else None

    off_plan = f"{base_plan},grad_minmax_fuse:off,const_hess_no_write:off"
    md5_off, pred_off = _train_and_digest({**params, "cuda_plan": off_plan}, X, y, rounds=8, weight=w)
    md5_on, pred_on = _train_and_digest({**params, "cuda_plan": base_plan}, X, y, rounds=8, weight=w)
    assert md5_on == md5_off
    assert np.array_equal(pred_on, pred_off)


@_REQUIRES_CUDA
@pytest.mark.parametrize("weighted", [False, True])
def test_multi_regression_vector_leaf_bagged_bit_identical_cuda(weighted):
    X, y, weight = _make_dataset(2050, 12, "multi_regression", seed=404, num_targets=8)
    params = {
        "device_type": "cuda",
        "objective": "multi_regression",
        "num_class": 8,
        "tree_mode": "vector_leaf",
        "quant_mode": "fixedpoint",
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "seed": 29,
        "metric": "None",
        "verbosity": -1,
    }
    w = weight if weighted else None
    off_plan = "auto,grad_minmax_fuse:off,const_hess_no_write:off"
    md5_off, pred_off = _train_and_digest({**params, "cuda_plan": off_plan}, X, y, rounds=10, weight=w)
    md5_on, pred_on = _train_and_digest({**params, "cuda_plan": "auto"}, X, y, rounds=10, weight=w)
    assert md5_on == md5_off
    assert np.array_equal(pred_on, pred_off)


@_REQUIRES_CUDA
@pytest.mark.parametrize("num_data", [1, 33, 1023, 1024, 1025, 100000])
@pytest.mark.parametrize(
    ("objective", "extra"),
    [
        ("poisson", {}),
        ("fair", {"fair_c": 1.5}),
        ("multi_regression", {"num_class": 4, "tree_mode": "vector_leaf"}),
        ("regression_l1", {}),
        ("huber", {"alpha": 1.2}),
        ("quantile", {"alpha": 0.7}),
    ],
)
def test_chunk256_non_multiple_1024_sizes_bit_identical_cuda(num_data, objective, extra):
    num_targets = extra.get("num_class", 1)
    X, y, _ = _make_dataset(num_data, 8, objective, seed=500 + num_data, num_targets=num_targets)
    rounds = 3 if num_data == 100000 else 6
    params = {
        "device_type": "cuda",
        "objective": objective,
        "quant_mode": "fixedpoint",
        "num_leaves": 7,
        "max_depth": 3,
        "min_data_in_leaf": 1,
        "min_data_in_bin": 1,
        "learning_rate": 0.1,
        "seed": 7,
        "metric": "None",
        "verbosity": -1,
        **extra,
    }
    off_plan = "auto,grad_minmax_fuse:off,gradient_fp64_lean:off,const_hess_no_write:off"
    md5_off, pred_off = _train_and_digest({**params, "cuda_plan": off_plan}, X, y, rounds=rounds)
    md5_on, pred_on = _train_and_digest({**params, "cuda_plan": "auto"}, X, y, rounds=rounds)
    assert md5_on == md5_off
    assert np.array_equal(pred_on, pred_off)


@_REQUIRES_CUDA
@pytest.mark.parametrize("fair_c", [1e-4, 0.5, 1.0, 10.0, 1e4])
@pytest.mark.parametrize("weighted", [False, True])
def test_fair_extreme_and_boundary_cases_bit_identical_cuda(fair_c, weighted):
    """Exercise Fair lean fast path and fallback regimes (diff == 0, extreme residuals, wide fair_c)."""
    rows, cols = 2050, 8
    rng = np.random.default_rng(707)
    X = np.ascontiguousarray(rng.standard_normal((rows, cols)), dtype=np.float32)
    y = np.ascontiguousarray(rng.normal(0.0, 3.0, size=rows), dtype=np.float32)
    init_score = rng.normal(0.0, 2.0, size=rows).astype(np.float64)
    init_score[:128] = y[:128].astype(np.float64)  # exact diff == 0.0 -> fallback
    init_score[128:256] = y[128:256].astype(np.float64) + 1e-12  # near-zero residual
    init_score[256:384] = 1e6  # very large positive residual
    init_score[384:512] = -1e6  # very large negative residual
    weight = np.ascontiguousarray(rng.uniform(0.2, 3.0, size=rows), dtype=np.float32) if weighted else None

    for quant_mode in ("fixedpoint", "none"):
        base_plan = "auto" if quant_mode != "none" else "auto,nonquant_deterministic:on"
        params = {
            "device_type": "cuda",
            "objective": "fair",
            "fair_c": fair_c,
            "boost_from_average": False,
            "quant_mode": quant_mode,
            "num_leaves": 15,
            "max_depth": 4,
            "min_data_in_leaf": 10,
            "learning_rate": 0.05,
            "seed": 77,
            "metric": "None",
            "verbosity": -1,
        }
        off_plan = f"{base_plan},grad_minmax_fuse:off,gradient_fp64_lean:off"
        md5_off, pred_off = _train_and_digest(
            {**params, "cuda_plan": off_plan}, X, y, rounds=8, weight=weight, init_score=init_score
        )
        md5_on, pred_on = _train_and_digest(
            {**params, "cuda_plan": base_plan}, X, y, rounds=8, weight=weight, init_score=init_score
        )
        assert md5_on == md5_off
        assert np.array_equal(pred_on, pred_off)
