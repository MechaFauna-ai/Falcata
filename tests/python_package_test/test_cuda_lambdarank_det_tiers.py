# coding: utf-8
"""Comprehensive parity & determinism tests for CUDA deterministic LambdaRank across all BLOCK_DIM tiers.

Verifies:
1. All BLOCK_DIM tiers (64, 128, 256, 512, 1024, 2048, and >2048 sorted) match CPU LambdaRank
   with quant_mode="none" and deterministic=True across lambdarank_norm={True, False} and
   lambdarank_truncation_level={10, 30, 100}.
2. Exact bit-identical model_to_string() MD5 and predictions across repeated CUDA runs (both
   quant_mode="none" and default quant_mode="fixedpoint").
3. Edge cases: ties, all-equal labels, single-item queries, and weighted vs unweighted datasets.
"""

import os

import numpy as np
import pytest

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda", reason="requires CUDA-enabled Falcata"
)


def _make_ranking_data(group, seed=0, ties=False, all_equal_label=None, weighted=False):
    rng = np.random.default_rng(seed)
    rows = sum(group)
    X = rng.standard_normal((rows, 8)).astype(np.float32)
    if ties:
        X = np.round(X * 2.0) / 2.0
    if all_equal_label is not None:
        y = np.full(rows, float(all_equal_label), dtype=np.float64)
    else:
        rel = X[:, 0] + 0.5 * X[:, 1] - 0.3 * X[:, 2] + 0.7 * rng.standard_normal(rows)
        y = np.digitize(rel, [-1.0, 0.0, 0.8, 1.6]).astype(np.float64)
    w = rng.uniform(0.5, 1.5, size=rows).astype(np.float32) if weighted else None
    return X, y, w


def _train_model(device, X, y, group, weight=None, extra=None, rounds=3):
    params = {
        "objective": "lambdarank",
        "device_type": device,
        "deterministic": True,
        "num_leaves": 7,
        "min_data_in_leaf": 1,
        "learning_rate": 0.1,
        "seed": 0,
        "num_threads": 8,
        "verbose": -1,
        **(extra or {}),
    }
    ds = flc.Dataset(X, label=y, group=group, weight=weight, params=params)
    booster = flc.train(params, ds, num_boost_round=rounds)
    model_str = booster.model_to_string()
    preds = booster.predict(X, deterministic=True)
    return model_str, preds


_TIER_GROUPS = {
    "q10": [10] * 40,  # BLOCK_DIM=64
    "q50": [50] * 16,  # BLOCK_DIM=64
    "q100": [100] * 10,  # BLOCK_DIM=128
    "q200": [200] * 6,  # BLOCK_DIM=256
    "q400": [400] * 4,  # BLOCK_DIM=512
    "q800": [800] * 3,  # BLOCK_DIM=1024, MAX_ITEMS=1024
    "q1500": [1500, 1200],  # BLOCK_DIM=1024, MAX_ITEMS=2048
    "q2200": [2200, 2100],  # Sorted_Deterministic (>2048)
}


@_REQUIRES_CUDA
@pytest.mark.parametrize("tier_name", list(_TIER_GROUPS.keys()))
@pytest.mark.parametrize("norm", [True, False])
@pytest.mark.parametrize("trunc", [10, 30, 100])
def test_cuda_lambdarank_det_tiers_cpu_parity(tier_name, norm, trunc):
    group = _TIER_GROUPS[tier_name]
    X, y, w = _make_ranking_data(group, seed=17)
    extra = {
        "lambdarank_norm": norm,
        "lambdarank_truncation_level": trunc,
        "quant_mode": "none",
    }
    model_cuda_1, pred_cuda_1 = _train_model("cuda", X, y, group, weight=w, extra=extra)
    model_cuda_2, pred_cuda_2 = _train_model("cuda", X, y, group, weight=w, extra=extra)
    _, pred_cpu = _train_model("cpu", X, y, group, weight=w, extra=extra)

    assert model_cuda_1 == model_cuda_2
    np.testing.assert_array_equal(pred_cuda_1, pred_cuda_2)
    np.testing.assert_allclose(pred_cuda_1, pred_cpu, rtol=0, atol=1e-12)


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    "tier_name", ["q50", "q100", "q200", "q400", "q800", "q1500", "q2200"]
)
@pytest.mark.parametrize("norm", [True, False])
def test_cuda_lambdarank_det_fixedpoint_reproducible(tier_name, norm):
    group = _TIER_GROUPS[tier_name]
    X, y, w = _make_ranking_data(group, seed=29)
    extra = {"lambdarank_norm": norm, "num_leaves": 15, "min_data_in_leaf": 20}
    model_1, pred_1 = _train_model("cuda", X, y, group, weight=w, extra=extra, rounds=5)
    model_2, pred_2 = _train_model("cuda", X, y, group, weight=w, extra=extra, rounds=5)
    assert model_1 == model_2
    np.testing.assert_array_equal(pred_1, pred_2)
    assert np.all(np.isfinite(pred_1))


@_REQUIRES_CUDA
@pytest.mark.parametrize("norm", [True, False])
@pytest.mark.parametrize(
    ("case_id", "group", "kwargs"),
    [
        ("ties", [100] * 8, {"ties": True}),
        ("all_equal_zero", [100] * 6, {"all_equal_label": 0}),
        ("all_equal_two", [100] * 6, {"all_equal_label": 2}),
        ("singletons_mixed", [1, 1, 50, 1, 100, 1, 200, 1], {}),
        ("weighted_q100", [100] * 8, {"weighted": True}),
        ("weighted_q1500", [1500, 50], {"weighted": True}),
        ("weighted_sorted", [2200, 100], {"weighted": True}),
    ],
)
def test_cuda_lambdarank_det_edge_cases(norm, case_id, group, kwargs):
    X, y, w = _make_ranking_data(group, seed=41, **kwargs)
    extra = {"lambdarank_norm": norm, "quant_mode": "none"}
    model_1, pred_cuda = _train_model("cuda", X, y, group, weight=w, extra=extra)
    model_2, pred_cuda_2 = _train_model("cuda", X, y, group, weight=w, extra=extra)
    _, pred_cpu = _train_model("cpu", X, y, group, weight=w, extra=extra)

    assert model_1 == model_2, f"non-deterministic model on {case_id}"
    np.testing.assert_array_equal(pred_cuda, pred_cuda_2)
    np.testing.assert_allclose(pred_cuda, pred_cpu, rtol=0, atol=1e-12)
