"""Regression tests for PR 2: multi-GPU bagging redraws and tree_learner=feature fixes."""

import os

import numpy as np
import pytest

import falcata as flc

cuda_only = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="CUDA tests run only when TASK=cuda",
)


@cuda_only
def test_small_n_bagging_redraw_after_full_sample_seed8():
    """Verify small-N Philox bagging redraws on iter 1 even when iter 0 kept 8/8 rows (seed=8)."""
    rng = np.random.default_rng(123)
    X = rng.standard_normal((8, 4)).astype(np.float32)
    y = (X[:, 0] * 1.5 - X[:, 1] * 0.7 + 0.1).astype(np.float32)

    params_bag = {
        "objective": "regression",
        "device_type": "cuda",
        "learning_rate": 0.2,
        "num_leaves": 4,
        "min_data_in_leaf": 1,
        "min_data_in_bin": 1,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "bagging_seed": 8,
        "deterministic": True,
        "seed": 11,
        "verbose": -1,
    }
    params_nobag = {**params_bag, "bagging_fraction": 1.0, "bagging_freq": 0}

    bst_bag = flc.train(params_bag, flc.Dataset(X, label=y), num_boost_round=4)
    bst_nobag = flc.train(params_nobag, flc.Dataset(X, label=y), num_boost_round=4)
    # Iter 0 keeps 8/8 rows with seed=8, so iter 0 matches; iter 1+ MUST redraw (< 8 rows) and diverge from nobag.
    diff = float(np.max(np.abs(bst_bag.predict(X) - bst_nobag.predict(X))))
    assert diff > 1e-6, f"Small-N bagging froze after full iter-0 draw (max_diff={diff})"


@cuda_only
def test_feature_parallel_single_rank_leafwise_categorical_monotone_and_bynode():
    """Verify tree_learner=feature with leaf-wise (max_depth=-1), categoricals, monotone, and bynode matches serial."""
    rng = np.random.default_rng(99)
    n = 1024
    X_num = rng.standard_normal((n, 6)).astype(np.float32)
    cat0 = rng.integers(0, 6, size=n).astype(np.float32)
    cat1 = rng.integers(0, 8, size=n).astype(np.float32)
    X = np.column_stack([X_num, cat0, cat1])
    y = (
        1.2 * X_num[:, 0]
        - 0.8 * X_num[:, 1]
        + (cat0 == 2).astype(np.float32) * 1.5
        - (cat1 >= 5).astype(np.float32) * 0.9
        + rng.normal(0, 0.2, n)
    ).astype(np.float32)

    base = {
        "objective": "regression",
        "device_type": "cuda",
        "num_leaves": 15,
        "max_depth": -1,
        "learning_rate": 0.1,
        "feature_fraction": 0.8,
        "feature_fraction_bynode": 0.8,
        "monotone_constraints": [1, -1, 0, 0, 0, 0, 0, 0],
        "monotone_constraints_method": "intermediate",
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "bagging_seed": 5,
        "deterministic": True,
        "seed": 7,
        "verbose": -1,
    }
    d1 = flc.Dataset(X, label=y, categorical_feature=[6, 7])
    b_serial = flc.train(base, d1, num_boost_round=12)

    d2 = flc.Dataset(X, label=y, categorical_feature=[6, 7])
    b_fp = flc.train(
        {**base, "tree_learner": "feature", "num_gpu": 1, "gpu_device_id_list": "0"}, d2, num_boost_round=12
    )
    diff = float(np.max(np.abs(b_serial.predict(X) - b_fp.predict(X))))
    assert diff < 1e-10, f"feature-parallel vs serial mismatch: {diff}"
