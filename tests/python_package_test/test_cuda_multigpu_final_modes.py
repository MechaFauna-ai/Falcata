# coding: utf-8
"""Multi-GPU parity tests for the final lifted modes:
- linear_tree=True (standard + RefitTree)
- linear_tree=True + linear_split_gain=True (GBDT-PL)
- split_axis="sparse_oblique" (histogram, adaptive, exact, MHLD)
- tree_mode="vector_leaf" (multi_regression, multi_quantile, multiclass + SketchBoost)
- feature_views (rotating view datasets + bagging + rollback + reset_parameter)
"""

import os
import subprocess
import sys

import numpy as np
import pytest

import falcata as flc


def _cuda_device_count():
    """Count the CUDA devices in a child process.

    cudaGetDeviceCount initializes the CUDA driver, and an initialized driver does not survive a fork: called here
    while pytest loads this file, it broke every CUDA test of a ``pytest --forked`` run ("initialization error").
    """
    if os.environ.get("TASK") != "cuda":
        return 0
    code = (
        "import ctypes\n"
        "for name in ('libcudart.so', 'libcudart.so.12', 'libcudart.so.13'):\n"
        "    try:\n"
        "        lib = ctypes.CDLL(name)\n"
        "    except OSError:\n"
        "        continue\n"
        "    count = ctypes.c_int(0)\n"
        "    if lib.cudaGetDeviceCount(ctypes.byref(count)) == 0:\n"
        "        print(count.value)\n"
        "        break\n"
        "else:\n"
        "    print(0)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False)
    return int(result.stdout.strip() or 0)


_NUM_GPUS = _cuda_device_count()
pytestmark = pytest.mark.skipif(
    os.environ.get("TASK") != "cuda" or _NUM_GPUS < 2,
    reason="Requires TASK=cuda and >= 2 physical CUDA GPUs",
)


def _make_reg_data(seed=42, n=400, p=8, with_nan=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.8 * X[:, 2] * X[:, 3] + rng.normal(0, 0.25, size=n)).astype(np.float32)
    if with_nan:
        X[0, 3] = np.nan
        X[n - 1, 4] = np.nan
    return X, y


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize("linear_split_gain", [False, True])
def test_multigpu_linear_tree_parity(tree_learner, linear_split_gain):
    X, y = _make_reg_data(seed=101, n=360, p=8, with_nan=not linear_split_gain)
    ds1 = flc.Dataset(X, y, params={"device_type": "cuda", "linear_tree": True, "verbose": -1})
    ds2 = flc.Dataset(X, y, params={"device_type": "cuda", "linear_tree": True, "verbose": -1})
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "linear_tree": True,
        "linear_split_gain": linear_split_gain,
        "linear_lambda": 0.1,
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "max_depth": 4,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "seed": 42,
        "verbose": -1,
    }
    m1 = flc.train({**base, "num_gpu": 1}, ds1, num_boost_round=6)
    m2 = flc.train({**base, "num_gpu": 2, "tree_learner": tree_learner}, ds2, num_boost_round=6)
    p1 = m1.predict(X)
    p2 = m2.predict(X)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize("split_mode", ["histogram", "adaptive", "exact"])
@pytest.mark.parametrize("weights_mode", ["continuous", "mhld"])
def test_multigpu_sparse_oblique_parity(tree_learner, split_mode, weights_mode):
    X, y = _make_reg_data(seed=202, n=320, p=6)
    ds1 = flc.Dataset(X, y, params={"device_type": "cuda", "split_axis": "sparse_oblique", "verbose": -1})
    ds2 = flc.Dataset(X, y, params={"device_type": "cuda", "split_axis": "sparse_oblique", "verbose": -1})
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "split_axis": "sparse_oblique",
        "sparse_oblique_split_mode": split_mode,
        "sparse_oblique_weights": weights_mode,
        "sparse_oblique_mhld": weights_mode == "mhld",
        "sparse_oblique_normalization": "standard_deviation",
        "quant_mode": "none",
        "max_depth": 3,
        "num_leaves": 8,
        "min_data_in_leaf": 10,
        "seed": 42,
        "sparse_oblique_seed": 77,
        "verbose": -1,
    }
    m1 = flc.train({**base, "num_gpu": 1}, ds1, num_boost_round=4)
    m2 = flc.train({**base, "num_gpu": 2, "tree_learner": tree_learner}, ds2, num_boost_round=4)
    p1 = m1.predict(X)
    p2 = m2.predict(X)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
def test_multigpu_vector_leaf_multireg_parity(tree_learner, quant_mode):
    rng = np.random.default_rng(303)
    n, p, t = 400, 8, 3
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = np.stack(
        [
            1.5 * X[:, 0] - 0.5 * X[:, 1],
            -1.0 * X[:, 1] + 0.8 * X[:, 2],
            0.5 * X[:, 0] + 1.2 * X[:, 3],
        ],
        axis=1,
    ).astype(np.float32)
    ds1 = flc.Dataset(X, y, params={"device_type": "cuda", "verbose": -1})
    ds2 = flc.Dataset(X, y, params={"device_type": "cuda", "verbose": -1})
    base = {
        "device_type": "cuda",
        "objective": "multi_regression",
        "num_class": t,
        "tree_mode": "vector_leaf",
        "quant_mode": quant_mode,
        "quant_bins": 64,
        "cuda_plan": "auto,nonquant_deterministic:on",
        "max_depth": 4,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "seed": 42,
        "verbose": -1,
    }
    m1 = flc.train({**base, "num_gpu": 1}, ds1, num_boost_round=6)
    m2 = flc.train({**base, "num_gpu": 2, "tree_learner": tree_learner}, ds2, num_boost_round=6)
    p1 = m1.predict(X)
    p2 = m2.predict(X)
    assert p2.shape == (n, t)
    np.testing.assert_allclose(p2, p1, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize("sketch_method", ["none", "top_k", "random_proj"])
def test_multigpu_vector_leaf_multiclass_and_multiquantile_parity(tree_learner, sketch_method):
    rng = np.random.default_rng(404)
    n, p = 360, 8
    X = rng.normal(size=(n, p)).astype(np.float32)
    logits = np.stack([X[:, 0], -X[:, 1], 0.6 * X[:, 2], -0.4 * X[:, 3]], axis=1)
    y_mc = np.argmax(logits + rng.normal(0, 0.2, size=logits.shape), axis=1).astype(np.float32)
    ds1 = flc.Dataset(X, y_mc, params={"device_type": "cuda", "verbose": -1})
    ds2 = flc.Dataset(X, y_mc, params={"device_type": "cuda", "verbose": -1})
    base = {
        "device_type": "cuda",
        "objective": "multiclass",
        "num_class": 4,
        "tree_mode": "vector_leaf",
        "sketch_method": sketch_method,
        **({} if sketch_method == "none" else {"sketch_outputs": 2}),
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "max_depth": 4,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "seed": 42,
        "verbose": -1,
    }
    m1 = flc.train({**base, "num_gpu": 1}, ds1, num_boost_round=5)
    m2 = flc.train({**base, "num_gpu": 2, "tree_learner": tree_learner}, ds2, num_boost_round=5)
    np.testing.assert_allclose(m2.predict(X), m1.predict(X), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
def test_multigpu_vector_leaf_multiquantile_and_model_shrink_parity(tree_learner):
    rng = np.random.default_rng(405)
    n, p = 360, 8
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (1.5 * X[:, 0] - 0.9 * X[:, 1] + rng.normal(0, 0.5, size=n)).astype(np.float32)
    ds1 = flc.Dataset(X, y, params={"device_type": "cuda", "verbose": -1})
    ds2 = flc.Dataset(X, y, params={"device_type": "cuda", "verbose": -1})
    base = {
        "device_type": "cuda",
        "objective": "multi_quantile",
        "quantile_alpha": [0.2, 0.5, 0.8],
        "tree_mode": "vector_leaf",
        "model_shrink_rate": 0.05,
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "max_depth": 4,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "seed": 42,
        "verbose": -1,
    }
    m1 = flc.train({**base, "num_gpu": 1}, ds1, num_boost_round=5)
    m2 = flc.train({**base, "num_gpu": 2, "tree_learner": tree_learner}, ds2, num_boost_round=5)
    p1 = m1.predict(X)
    p2 = m2.predict(X)
    assert p2.shape == (n, 3)
    np.testing.assert_allclose(p2, p1, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
def test_multigpu_feature_views_parity(tree_learner):
    rng = np.random.default_rng(505)
    n, p = 360, 8
    X0 = rng.normal(size=(n, p)).astype(np.float32)
    X1 = (0.85 * X0 + 0.15 * rng.normal(size=(n, p))).astype(np.float32)
    y = (1.8 * X0[:, 0] - 1.2 * X0[:, 1] + rng.normal(0, 0.2, size=n)).astype(np.float32)
    v0_a = flc.Dataset(X0, y, params={"device_type": "cuda", "verbose": -1})
    v1_a = flc.Dataset(X1, y, reference=v0_a, params={"device_type": "cuda", "verbose": -1})
    v0_b = flc.Dataset(X0, y, params={"device_type": "cuda", "verbose": -1})
    v1_b = flc.Dataset(X1, y, reference=v0_b, params={"device_type": "cuda", "verbose": -1})

    base = {
        "device_type": "cuda",
        "objective": "regression",
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "bagging_fraction": 0.8,
        "bagging_freq": 2,
        "cegb_tradeoff": 1.0,
        "cegb_penalty_feature_coupled": [3.0] * p,
        "max_depth": 4,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "seed": 42,
        "bagging_seed": 17,
        "verbose": -1,
    }
    b1 = flc.Booster(params={**base, "num_gpu": 1}, train_set=v0_a)
    b1.set_feature_views([v0_a, v1_a])
    b2 = flc.Booster(params={**base, "num_gpu": 2, "tree_learner": tree_learner}, train_set=v0_b)
    b2.set_feature_views([v0_b, v1_b])
    for _ in range(6):
        b1.update()
        b2.update()
    b1.rollback_one_iter()
    b2.rollback_one_iter()
    b1.update()
    b2.update()
    # Detach views, train, rollback, train again (verifies bagging sync & direct subtract rollback).
    b1.set_feature_views([])
    b2.set_feature_views([])
    b1.update()
    b2.update()
    b1.rollback_one_iter()
    b2.rollback_one_iter()
    b1.update()
    b2.update()
    np.testing.assert_allclose(b2.predict(X0), b1.predict(X0), rtol=1e-4, atol=1e-4)

    # DART + feature_views parity
    dart_base = {
        "device_type": "cuda",
        "boosting": "dart",
        "drop_rate": 0.5,
        "drop_seed": 11,
        "objective": "regression",
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "max_depth": 4,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "seed": 42,
        "verbose": -1,
    }
    d1 = flc.Booster(params={**dart_base, "num_gpu": 1}, train_set=v0_a)
    d1.set_feature_views([v0_a, v1_a])
    d2 = flc.Booster(params={**dart_base, "num_gpu": 2, "tree_learner": tree_learner}, train_set=v0_b)
    d2.set_feature_views([v0_b, v1_b])
    for _ in range(6):
        d1.update()
        d2.update()
    np.testing.assert_allclose(d2.predict(X0), d1.predict(X0), rtol=1e-4, atol=1e-4)
