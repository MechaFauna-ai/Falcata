# coding: utf-8
"""Regression tests for deterministic host BoostFromScore and pointwise metric reductions (#754)."""

import hashlib
import os

import numpy as np
import pytest

import falcata as flc


@pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)
@pytest.mark.parametrize("objective", ["fair", "huber"])
@pytest.mark.parametrize("quant_mode", ["fixedpoint", "stochastic"])
def test_cuda_weighted_goss_model_repeatable(objective, quant_mode):
    rng = np.random.default_rng(2026)
    n = 60_000
    x = np.ascontiguousarray(rng.standard_normal((n, 12)), dtype=np.float32)
    y = np.ascontiguousarray(0.8 * x[:, 0] - 0.6 * x[:, 1] + 0.5 * rng.standard_normal(n), dtype=np.float32)
    w = np.ascontiguousarray(rng.uniform(0.3, 2.7, size=n), dtype=np.float32)

    params = {
        "device_type": "cuda",
        "objective": objective,
        "data_sample_strategy": "goss",
        "quant_mode": quant_mode,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "seed": 42,
        "metric": "None",
        "verbose": -1,
    }
    hashes = []
    for _ in range(6):
        ds = flc.Dataset(x, label=y, weight=w, params=params)
        bst = flc.train(params, ds, num_boost_round=12)
        hashes.append(hashlib.md5(bst.model_to_string().encode()).hexdigest())
    assert len(set(hashes)) == 1, f"Non-repeatable hashes for {objective}/{quant_mode}: {hashes}"


@pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)
@pytest.mark.parametrize(
    ("objective", "metric"),
    [("fair", "fair"), ("huber", "huber"), ("regression", "l2")],
)
def test_cuda_goss_metric_bit_identical(objective, metric):
    rng = np.random.default_rng(7)
    n = 50_000
    x = np.ascontiguousarray(rng.standard_normal((n, 12)), dtype=np.float32)
    y = np.ascontiguousarray(rng.standard_normal(n), dtype=np.float32)
    w = np.ascontiguousarray(rng.uniform(0.3, 2.7, size=n), dtype=np.float32)

    params = {
        "device_type": "cuda",
        "objective": objective,
        "metric": metric,
        "data_sample_strategy": "goss",
        "deterministic": True,
        "seed": 42,
        "verbose": -1,
    }
    vals = []
    for _ in range(8):
        evals = {}
        ds = flc.Dataset(x, label=y, weight=w, params=params)
        flc.train(params, ds, num_boost_round=5, valid_sets=[ds], callbacks=[flc.record_evaluation(evals)])
        key = next(iter(evals["training"].keys()))
        vals.append(evals["training"][key][-1])
    assert len(set(vals)) == 1, f"Non-repeatable metric values for {objective}/{metric}: {vals}"


@pytest.mark.parametrize("deterministic", [False, True])
def test_cpu_pointwise_metrics_and_init_score_repeatable(deterministic):
    rng = np.random.default_rng(19)
    n = 40_000
    x = np.ascontiguousarray(rng.standard_normal((n, 8)), dtype=np.float32)
    y = np.ascontiguousarray(rng.standard_normal(n), dtype=np.float32)
    w = np.ascontiguousarray(rng.uniform(0.2, 3.0, size=n), dtype=np.float32)

    params = {
        "device_type": "cpu",
        "objective": "fair",
        "metric": ["fair", "huber", "l2", "r2"],
        "deterministic": deterministic,
        "num_threads": 4,
        "seed": 7,
        "verbose": -1,
    }
    snapshots = []
    for _ in range(6):
        evals = {}
        ds = flc.Dataset(x, label=y, weight=w, params=params)
        bst = flc.train(params, ds, num_boost_round=4, valid_sets=[ds], callbacks=[flc.record_evaluation(evals)])
        metric_tuple = tuple(evals["training"][k][-1] for k in sorted(evals["training"].keys()))
        snapshots.append((hashlib.md5(bst.model_to_string().encode()).hexdigest(), metric_tuple))
    assert len(set(snapshots)) == 1, f"Non-repeatable CPU runs (deterministic={deterministic}): {snapshots}"


@pytest.mark.parametrize(
    ("objective", "metrics", "label_kind"),
    [
        ("fair", ["fair", "huber", "l2", "r2"], "reg"),
        ("binary", ["binary_logloss", "binary_error"], "bin"),
        ("cross_entropy", ["cross_entropy", "kullback_leibler"], "prob"),
        ("cross_entropy_lambda", ["cross_entropy_lambda"], "prob"),
        ("multi_regression", ["multi_rmse"], "multi"),
    ],
)
def test_cpu_deterministic_thread_count_independent(objective, metrics, label_kind):
    rng = np.random.default_rng(29)
    n = 36_000
    x = np.ascontiguousarray(rng.standard_normal((n, 6)), dtype=np.float32)
    w = np.ascontiguousarray(rng.uniform(0.3, 2.5, size=n), dtype=np.float32)
    extra = {}
    if label_kind == "reg":
        y = np.ascontiguousarray(rng.standard_normal(n), dtype=np.float32)
    elif label_kind == "bin":
        y = (rng.random(n) > 0.4).astype(np.float32)
    elif label_kind == "prob":
        y = rng.uniform(0.05, 0.95, size=n).astype(np.float32)
    else:
        y = np.ascontiguousarray(rng.standard_normal((n, 2)), dtype=np.float32)
        extra["num_class"] = 2

    snapshots = []
    for nt in (1, 3, 4):
        params = {
            "device_type": "cpu",
            "objective": objective,
            "metric": metrics,
            "deterministic": True,
            "num_threads": nt,
            "seed": 11,
            "verbose": -1,
            **extra,
        }
        evals = {}
        ds = flc.Dataset(x, label=y, weight=w, params=params)
        bst = flc.train(params, ds, num_boost_round=3, valid_sets=[ds], callbacks=[flc.record_evaluation(evals)])
        trees_only = bst.model_to_string().split("parameters:")[0]
        metric_tuple = tuple(evals["training"][k][-1] for k in sorted(evals["training"].keys()))
        snapshots.append((trees_only, metric_tuple))
    assert snapshots[0] == snapshots[1] == snapshots[2]
