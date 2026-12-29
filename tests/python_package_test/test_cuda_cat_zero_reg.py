# coding: utf-8
"""Regression tests for CUDA categorical training with zero regularisation and extreme gradients (#757)."""

import os

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)

ZERO_REG = {
    "device_type": "cuda",
    "cat_l2": 0,
    "cat_smooth": 0,
    "min_data_per_group": 1,
    "lambda_l2": 0,
    "min_data_in_leaf": 1,
    "min_sum_hessian_in_leaf": 0,
    "verbose": -1,
}


@pytest.mark.parametrize("cuda_plan", ["auto", "auto,hybrid:off"])
@pytest.mark.parametrize("quant_mode", ["fixedpoint", "none"])
def test_cat_zero_regularisation_no_crash_cuda(cuda_plan, quant_mode):
    rng = np.random.default_rng(7)
    n = 20000
    x = np.column_stack([rng.integers(0, 48, n), rng.standard_normal(n)]).astype(float)
    y = (x[:, 0] % 7) + rng.standard_normal(n) * 0.1
    params = {
        **ZERO_REG,
        "objective": "regression",
        "cuda_plan": cuda_plan,
        "quant_mode": quant_mode,
    }
    bst = flc.train(params, flc.Dataset(x, y, categorical_feature=[0]), num_boost_round=20)
    preds = bst.predict(x)
    assert preds.shape == (n,)
    assert np.isfinite(preds).all()


def test_cat_zero_regularisation_high_cardinality_global_mem_cuda():
    rng = np.random.default_rng(13)
    n = 10000
    # Feature 0 (> 256 bins) forces the global-memory categorical kernel for all features;
    # feature 1 (48 bins) then exercises the global kernel's compacted SMEM sort path with NaN/Inf keys.
    x = np.column_stack([rng.integers(0, 320, n), rng.integers(0, 48, n), rng.standard_normal(n)]).astype(float)
    y = (x[:, 0] % 11) + (x[:, 1] % 5) + rng.standard_normal(n) * 0.1
    params = {
        **ZERO_REG,
        "objective": "regression",
        "quant_mode": "none",
        "max_bin": 512,
    }
    bst = flc.train(params, flc.Dataset(x, y, categorical_feature=[0, 1]), num_boost_round=10)
    preds = bst.predict(x)
    assert preds.shape == (n,)
    assert np.isfinite(preds).all()


def test_cat_global_mem_one_hot_mfb_offset_cuda():
    rng = np.random.default_rng(17)
    n = 6000
    # Feature 0 (> 256 bins) forces global-memory categorical path; max_cat_to_onehot=512
    # routes both features through the global-memory one-hot branch.
    x = np.column_stack([rng.integers(0, 300, n), rng.integers(0, 16, n), rng.standard_normal(n)]).astype(float)
    y = (x[:, 1] == 0).astype(float) * 3.0 + rng.standard_normal(n) * 0.1
    params = {
        **ZERO_REG,
        "objective": "regression",
        "quant_mode": "none",
        "max_bin": 512,
        "max_cat_to_onehot": 512,
    }
    bst = flc.train(params, flc.Dataset(x, y, categorical_feature=[0, 1]), num_boost_round=8)
    preds = bst.predict(x)
    assert preds.shape == (n,)
    assert np.isfinite(preds).all()


@pytest.mark.parametrize(
    "case",
    ["huge_grad", "tiny_hess", "zero_grad", "neg_zero_grad", "whole_cat_zero_hess"],
)
def test_cat_zero_regularisation_custom_objective_extremes_cuda(case):
    rng = np.random.default_rng(19)
    n = 4000
    x = np.column_stack([rng.integers(0, 48, n), rng.standard_normal(n)]).astype(float)
    y = (x[:, 0] % 5).astype(float)
    zero_hess_cats = x[:, 0] < 4

    def fobj(preds, train_data):
        labels = train_data.get_label()
        diff = np.clip(preds - labels, -1e6, 1e6)
        if case == "huge_grad":
            grad = np.where(diff >= 0, 1e30, -1e30).astype(np.float32)
            hess = np.full_like(grad, 1e-20)
        elif case == "tiny_hess":
            grad = diff.astype(np.float32)
            hess = np.full_like(grad, 1e-30)
        elif case == "zero_grad":
            grad = np.zeros_like(diff, dtype=np.float32)
            hess = np.ones_like(diff, dtype=np.float32)
        elif case == "neg_zero_grad":
            grad = np.full_like(diff, -0.0, dtype=np.float32)
            hess = np.ones_like(diff, dtype=np.float32)
        else:  # whole_cat_zero_hess: guarantees exact +-Inf sort ratios at the root
            grad = np.where(x[:, 0] < 2, 1.0, -1.0).astype(np.float32)
            hess = np.where(zero_hess_cats, 0.0, 1.0).astype(np.float32)
        return grad, hess

    params = {
        **ZERO_REG,
        "objective": fobj,
        "quant_mode": "none",
        # Keep cat_smooth=0 so whole_cat_zero_hess still produces exact +-Inf sort ratios
        # (grad / (0 + 0)) at the root; the all-zero l2 case is checked separately below.
        "lambda_l2": 1e-3 if case == "whole_cat_zero_hess" else 0,
    }
    bst = flc.train(params, flc.Dataset(x, y, categorical_feature=[0]), num_boost_round=8)
    preds = bst.predict(x)
    assert preds.shape == (n,)
    if case in ("zero_grad", "neg_zero_grad", "whole_cat_zero_hess"):
        assert np.isfinite(preds).all()


def test_cat_whole_cat_zero_hess_zero_l2_clean_error_no_cuda_fault():
    rng = np.random.default_rng(31)
    n = 4000
    x = np.column_stack([rng.integers(0, 48, n), rng.standard_normal(n)]).astype(float)
    y = (x[:, 0] % 5).astype(float)
    zero_hess_cats = x[:, 0] < 4

    def fobj(_preds, _train_data):
        grad = np.where(x[:, 0] < 2, 1.0, -1.0).astype(np.float32)
        hess = np.where(zero_hess_cats, 0.0, 1.0).astype(np.float32)
        return grad, hess

    # With round-once count estimation, zero-Hessian categories estimate count 0 (< min_data_in_leaf=1)
    # and cannot be isolated into a zero-Hessian leaf, so training stays finite with no CUDA fault.
    bst_zero = flc.train(
        {**ZERO_REG, "objective": fobj, "quant_mode": "none"}, flc.Dataset(x, y, categorical_feature=[0]), 4
    )
    assert np.isfinite(bst_zero.predict(x)).all()

    # Verify the CUDA context remains clean (no sticky illegal memory access) on subsequent training.
    bst = flc.train(
        {**ZERO_REG, "objective": "regression", "quant_mode": "none"},
        flc.Dataset(x, y, categorical_feature=[0]),
        4,
    )
    assert np.isfinite(bst.predict(x)).all()


def test_cat_zero_regularisation_cpu_nan_comparator():
    rng = np.random.default_rng(29)
    n = 4000
    x = np.column_stack([rng.integers(0, 48, n), rng.standard_normal(n)]).astype(float)
    y = (x[:, 0] % 7) + rng.standard_normal(n) * 0.1
    params = {
        **ZERO_REG,
        "device_type": "cpu",
        "objective": "regression",
    }
    bst = flc.train(params, flc.Dataset(x, y, categorical_feature=[0]), num_boost_round=10)
    preds = bst.predict(x)
    assert preds.shape == (n,)
    assert np.isfinite(preds).all()


def test_cat_zero_regularisation_vector_leaf_cuda():
    rng = np.random.default_rng(23)
    n = 4000
    x = np.column_stack([rng.integers(0, 32, n), rng.standard_normal(n)]).astype(float)
    y = np.stack([(x[:, 0] % 5) + x[:, 1], -(x[:, 0] % 3) + 0.5 * x[:, 1]], axis=1)
    params = {
        **ZERO_REG,
        "objective": "multi_regression",
        "num_class": 2,
        "tree_mode": "vector_leaf",
        "quant_mode": "none",
    }
    bst = flc.train(params, flc.Dataset(x, y, categorical_feature=[0]), num_boost_round=10)
    preds = bst.predict(x)
    assert preds.shape == y.shape
    assert np.isfinite(preds).all()
