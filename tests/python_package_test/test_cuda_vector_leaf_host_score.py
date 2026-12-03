# coding: utf-8
"""Regression tests for host scoring of CUDA vector-leaf trees (#756)."""

import os

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _make_data(n_train=2000, n_valid=600, seed=7, with_cat=False):
    rng = np.random.default_rng(seed)
    if with_cat:
        x_tr = np.column_stack([rng.integers(0, 12, n_train).astype(float), rng.standard_normal((n_train, 8))])
        x_va = np.column_stack([rng.integers(0, 12, n_valid).astype(float), rng.standard_normal((n_valid, 8))])
    else:
        x_tr = rng.standard_normal((n_train, 10))
        x_va = rng.standard_normal((n_valid, 10))
    y_tr = np.stack([x_tr[:, 0] * 2.0, -x_tr[:, 1] * 3.0, x_tr[:, 2] * 4.0], axis=1)
    y_va = np.stack([x_va[:, 0] * 2.0, -x_va[:, 1] * 3.0, x_va[:, 2] * 4.0], axis=1)
    return x_tr, y_tr, x_va, y_va


@pytest.mark.parametrize("with_cat", [False, True])
@pytest.mark.parametrize("num_leaves", [4, 15])
def test_vector_leaf_shuffle_rollback_and_add_valid_cuda(with_cat, num_leaves):
    x_tr, y_tr, x_va, y_va = _make_data(with_cat=with_cat)
    cat = [0] if with_cat else "auto"
    params = {
        "device_type": "cuda",
        "objective": "multi_regression",
        "num_class": 3,
        "tree_mode": "vector_leaf",
        "quant_mode": "none" if with_cat else "fixedpoint",
        "num_leaves": num_leaves,
        "learning_rate": 0.2,
        "verbose": -1,
    }
    dtrain = flc.Dataset(x_tr, y_tr, categorical_feature=cat).construct()
    dval = flc.Dataset(x_va, y_va, reference=dtrain, categorical_feature=cat).construct()
    bst = flc.Booster(params, dtrain)
    for _ in range(5):
        bst.update()

    # shuffle_models slices CUDATree -> host Tree in models_, routing subsequent
    # CUDAScoreUpdater::AddScore calls through ScoreLinearTreeOnHost + Tree::AddPredictionToScore.
    bst.shuffle_models(0, 5)

    # Path A: add_valid rescores all host vector-leaf trees on the validation set.
    bst.add_valid(dval, "valid")
    eval_val = next(v for _, name, v, _ in bst.eval_valid() if name == "multi_rmse")
    true_val = float(np.sqrt(np.mean((y_va - bst.predict(x_va)) ** 2)))
    np.testing.assert_allclose(eval_val, true_val, rtol=1e-6)

    # Path B: rollback_one_iter negates the last host vector-leaf tree and subtracts
    # its contribution from both train and valid CUDAScoreUpdaters across all planes.
    bst.rollback_one_iter()
    eval_tr = next(v for _, name, v, _ in bst.eval_train() if name == "multi_rmse")
    true_tr = float(np.sqrt(np.mean((y_tr - bst.predict(x_tr)) ** 2)))
    np.testing.assert_allclose(eval_tr, true_tr, rtol=1e-6)

    eval_val_after = next(v for _, name, v, _ in bst.eval_valid() if name == "multi_rmse")
    true_val_after = float(np.sqrt(np.mean((y_va - bst.predict(x_va)) ** 2)))
    np.testing.assert_allclose(eval_val_after, true_val_after, rtol=1e-6)

    # Continuing training after rollback must keep train/valid scores consistent with predict().
    bst.update()
    eval_tr_next = next(v for _, name, v, _ in bst.eval_train() if name == "multi_rmse")
    true_tr_next = float(np.sqrt(np.mean((y_tr - bst.predict(x_tr)) ** 2)))
    np.testing.assert_allclose(eval_tr_next, true_tr_next, rtol=1e-6)


def test_vector_leaf_stump_shuffle_rollback_cuda():
    x_tr, y_tr, x_va, y_va = _make_data(n_train=500, n_valid=200, seed=13)
    params = {
        "device_type": "cuda",
        "objective": "multi_regression",
        "num_class": 3,
        "tree_mode": "vector_leaf",
        "min_data_in_leaf": 1000,  # forces 1-leaf stump trees
        "learning_rate": 0.25,
        "verbose": -1,
    }
    dtrain = flc.Dataset(x_tr, y_tr).construct()
    dval = flc.Dataset(x_va, y_va, reference=dtrain).construct()
    bst = flc.Booster(params, dtrain)
    for _ in range(4):
        bst.update()

    bst.shuffle_models(0, 4)
    bst.add_valid(dval, "valid")
    eval_val = next(v for _, name, v, _ in bst.eval_valid() if name == "multi_rmse")
    true_val = float(np.sqrt(np.mean((y_va - bst.predict(x_va)) ** 2)))
    np.testing.assert_allclose(eval_val, true_val, rtol=1e-6)

    bst.rollback_one_iter()
    eval_tr = next(v for _, name, v, _ in bst.eval_train() if name == "multi_rmse")
    true_tr = float(np.sqrt(np.mean((y_tr - bst.predict(x_tr)) ** 2)))
    np.testing.assert_allclose(eval_tr, true_tr, rtol=1e-6)
