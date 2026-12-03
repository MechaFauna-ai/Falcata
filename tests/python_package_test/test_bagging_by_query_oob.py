# coding: utf-8
"""Regression tests for bagging_by_query out-of-bag scoring and determinism (#753)."""

import hashlib
import os

import numpy as np
import pytest

import falcata as flc


def _make_query_data(layout, seed=7):
    rng = np.random.default_rng(seed)
    if layout == "mixed":
        sizes = rng.integers(5, 130, 400)
    elif layout == "q65":
        sizes = np.full(200, 65, dtype=np.int64)
    elif layout == "q513":
        sizes = np.full(40, 513, dtype=np.int64)
    else:
        raise ValueError(layout)
    n = int(sizes.sum())
    x = rng.standard_normal((n, 20))
    y = rng.integers(0, 5, n)
    return x, y, sizes


@pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)
@pytest.mark.parametrize("layout", ["mixed", "q65", "q513"])
def test_cuda_lambdarank_bagging_by_query_repeatable(layout):
    x, y, sizes = _make_query_data(layout)
    params = {
        "device_type": "cuda",
        "objective": "lambdarank",
        "deterministic": True,
        "seed": 3,
        "bagging_by_query": True,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "verbose": -1,
    }
    hashes = []
    for _ in range(3):
        bst = flc.train(params, flc.Dataset(x, y, group=sizes), num_boost_round=15)
        hashes.append(hashlib.md5(bst.model_to_string().encode()).hexdigest())
    assert len(set(hashes)) == 1, f"Non-repeatable hashes for layout={layout}: {hashes}"


@pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)
def test_cuda_bagging_by_query_oob_scores_match_predict():
    x, y, sizes = _make_query_data("mixed", seed=11)
    params = {
        "device_type": "cuda",
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [5],
        "deterministic": True,
        "seed": 5,
        "bagging_by_query": True,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "verbose": -1,
    }
    ds = flc.Dataset(x, y, group=sizes)
    bst = flc.train(params, ds, num_boost_round=10, keep_training_booster=True)
    inner_scores = bst._Booster__inner_predict(data_idx=0)
    pred_scores = bst.predict(x)
    np.testing.assert_allclose(inner_scores, pred_scores, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("layout", ["q65", "mixed"])
def test_cpu_bagging_by_query_oob_scores_match_predict(layout):
    x, y, sizes = _make_query_data(layout, seed=13)
    params = {
        "device_type": "cpu",
        "objective": "lambdarank",
        "deterministic": True,
        "seed": 5,
        "bagging_by_query": True,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "verbose": -1,
    }
    ds = flc.Dataset(x, y, group=sizes)
    bst = flc.train(params, ds, num_boost_round=10, keep_training_booster=True)
    inner_scores = bst._Booster__inner_predict(data_idx=0)
    pred_scores = bst.predict(x)
    np.testing.assert_allclose(inner_scores, pred_scores, rtol=1e-6, atol=1e-6)


def test_cpu_bagging_by_query_thread_count_independent_and_reset_edges():
    x, y, sizes = _make_query_data("q65", seed=17)
    base = {
        "device_type": "cpu",
        "objective": "lambdarank",
        "deterministic": True,
        "seed": 9,
        "bagging_by_query": True,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "verbose": -1,
    }
    models = [
        flc.train({**base, "num_threads": nt}, flc.Dataset(x, y, group=sizes), num_boost_round=6)
        .model_to_string()
        .split("parameters:")[0]
        for nt in (1, 4)
    ]
    assert models[0] == models[1]

    # Increasing num_threads mid-training must not overflow sampled_query_boundaries_thread_buffer_.
    bst = flc.train(
        {**base, "num_threads": 1},
        flc.Dataset(x, y, group=sizes, free_raw_data=False),
        num_boost_round=3,
        keep_training_booster=True,
    )
    bst.reset_parameter({"num_threads": 4})
    for _ in range(3):
        bst.update()
    np.testing.assert_allclose(bst._Booster__inner_predict(data_idx=0), bst.predict(x), rtol=1e-6, atol=1e-6)

    # Turning bagging off after bagging_by_query=True must compute gradients on all queries.
    bst.reset_parameter({"bagging_fraction": 1.0, "bagging_freq": 0})
    for _ in range(3):
        bst.update()
    np.testing.assert_allclose(bst._Booster__inner_predict(data_idx=0), bst.predict(x), rtol=1e-6, atol=1e-6)

    # Toggling bagging_by_query from False -> True via reset_parameter must not crash.
    bst2 = flc.train(
        {**base, "bagging_by_query": False, "num_threads": 2},
        flc.Dataset(x, y, group=sizes, free_raw_data=False),
        num_boost_round=2,
        keep_training_booster=True,
    )
    bst2.reset_parameter({"bagging_by_query": True})
    for _ in range(3):
        bst2.update()
    np.testing.assert_allclose(bst2._Booster__inner_predict(data_idx=0), bst2.predict(x), rtol=1e-6, atol=1e-6)


def test_bagging_by_query_without_groups_fails_cleanly():
    rng = np.random.default_rng(21)
    x = rng.standard_normal((200, 6))
    y = rng.standard_normal(200)
    params = {
        "device_type": "cpu",
        "objective": "regression",
        "bagging_by_query": True,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "verbose": -1,
    }
    with pytest.raises(flc.basic.FalcataError, match="bagging_by_query"):
        flc.train(params, flc.Dataset(x, y), num_boost_round=2)
