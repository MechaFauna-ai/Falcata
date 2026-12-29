# coding: utf-8
"""Regression tests for monotone_constraints_method=intermediate/advanced with missing values (#1497)."""

import os

import numpy as np
import pytest

import falcata as fl

HAS_CUDA = os.environ.get("TASK") == "cuda"
_DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _max_monotone_violation(booster, mc, backgrounds, *, zero_as_missing=False, n_grid=200):
    """Return the worst monotone violation across all constrained features and fixed backgrounds."""
    grid = np.linspace(-3.0, 3.0, n_grid)
    if zero_as_missing:
        grid = np.where(np.abs(grid) < 1e-6, 1e-4, grid)
    worst = 0.0
    for c, sign in enumerate(mc):
        if sign == 0:
            continue
        for bg in backgrounds:
            mat = np.tile(np.asarray(bg, dtype=np.float64), (n_grid, 1))
            mat[:, c] = grid
            preds = booster.predict(mat)
            violation = float(-(sign * np.diff(preds)).min())
            worst = max(worst, violation)
    return worst


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("method", ["basic", "intermediate", "advanced"])
def test_issue_1497_exact_reproducer_30_seeds(device, method):
    """Exact 30-seed reproducer from issue #1497 must have 0 violations on CPU and CUDA."""
    grid = np.linspace(-3.0, 3.0, 300)
    probe = np.column_stack([grid, np.full(300, np.nan)])
    n_viol = 0
    worst = 0.0
    for s in range(30):
        r = np.random.RandomState(s)
        X = r.randn(1000, 2)
        y = X[:, 0] + np.sin(2.0 * X[:, 1]) + 0.5 * r.randn(1000)
        X[r.rand(1000) < 0.1, 1] = np.nan
        p = {
            "objective": "regression",
            "verbosity": -1,
            "monotone_constraints": [1, 0],
            "monotone_constraints_method": method,
            "num_threads": 1,
            "device_type": device,
        }
        b = fl.train(p, fl.Dataset(X, y), 20)
        d = float(-np.diff(b.predict(probe)).min())
        if d > 1e-9:
            n_viol += 1
        worst = max(worst, d)
    assert n_viol == 0, f"{device}/{method}: {n_viol}/30 seeds violated monotonicity (worst={worst:.6f})"


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("method", ["intermediate", "advanced"])
@pytest.mark.parametrize(
    ("miss_constrained", "miss_unconstrained"),
    [(False, True), (True, False), (True, True)],
)
def test_monotone_multifeature_missingness_patterns(device, method, miss_constrained, miss_unconstrained):
    """Four-feature (+1, -1, 0, 0) tests with missing values in constrained, unconstrained, or both."""
    mc = [1, -1, 0, 0]
    backgrounds = [
        [0.0, 0.0, 0.0, 0.0],
        [-1.0, 1.0, 0.5, -0.5],
        [np.nan, np.nan, np.nan, np.nan],
        [0.2, -0.3, np.nan, 0.7],
        [0.2, -0.3, 0.7, np.nan],
        [np.nan, 0.4, np.nan, -0.8],
    ]
    for seed in range(6):
        r = np.random.RandomState(40 + seed)
        X = r.randn(1500, 4)
        y = X[:, 0] - 0.8 * X[:, 1] + np.sin(2.0 * X[:, 2]) + 0.5 * X[:, 3] ** 2 + 0.4 * r.randn(1500)
        for j, sign in enumerate(mc):
            if (sign != 0 and miss_constrained) or (sign == 0 and miss_unconstrained):
                X[r.rand(1500) < 0.08, j] = np.nan
        p = {
            "objective": "regression",
            "verbosity": -1,
            "monotone_constraints": mc,
            "monotone_constraints_method": method,
            "num_threads": 1,
            "device_type": device,
            "seed": seed,
        }
        b = fl.train(p, fl.Dataset(X, y), 30)
        worst = _max_monotone_violation(b, mc, backgrounds)
        assert worst <= 1e-9, f"{device}/{method} seed={seed}: violation={worst:.6f}"


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("method", ["intermediate", "advanced"])
def test_monotone_zero_as_missing_penalty_and_imputation(device, method):
    """Verify zero_as_missing, monotone_penalty > 0, categorical + NaN, and local_imputation."""
    r = np.random.RandomState(123)
    X = r.randn(1000, 3)
    y = X[:, 0] - X[:, 1] + np.cos(2.0 * X[:, 2]) + 0.4 * r.randn(1000)

    # 1. zero_as_missing=True
    X_zero = X.copy()
    X_zero[r.rand(1000, 3) < 0.1] = 0.0
    mc = [1, -1, 0]
    p_zero = {
        "objective": "regression",
        "verbosity": -1,
        "monotone_constraints": mc,
        "monotone_constraints_method": method,
        "zero_as_missing": True,
        "monotone_penalty": 1.0,
        "num_threads": 1,
        "device_type": device,
        "seed": 7,
    }
    b_zero = fl.train(p_zero, fl.Dataset(X_zero, y), 25)
    assert _max_monotone_violation(b_zero, mc, [[0.5, -0.5, 0.5], [0.0, 0.0, 0.0]], zero_as_missing=True) <= 1e-9

    # 2. missing_value_policy=local_imputation and random_local_imputation
    X_nan = X.copy()
    X_nan[r.rand(1000, 3) < 0.1] = np.nan
    for policy in ("local_imputation", "random_local_imputation"):
        p_imp = {
            "objective": "regression",
            "verbosity": -1,
            "monotone_constraints": mc,
            "monotone_constraints_method": method,
            "missing_value_policy": policy,
            "num_threads": 1,
            "device_type": device,
            "seed": 11,
        }
        b_imp = fl.train(p_imp, fl.Dataset(X_nan, y), 20)
        assert _max_monotone_violation(b_imp, mc, [[0.2, -0.2, 0.2], [np.nan, np.nan, np.nan]]) <= 1e-9

    # 3. Categorical + NaN numerical features
    X_cat = X_nan.copy()
    X_cat[:, 2] = r.randint(0, 6, size=1000)
    p_cat = {
        "objective": "regression",
        "verbosity": -1,
        "monotone_constraints": mc,
        "monotone_constraints_method": method,
        "num_threads": 1,
        "device_type": device,
        "seed": 13,
    }
    b_cat = fl.train(p_cat, fl.Dataset(X_cat, y, categorical_feature=[2]), 20)
    assert _max_monotone_violation(b_cat, mc, [[0.1, -0.1, 0.0], [np.nan, np.nan, 3.0]]) <= 1e-9


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("method", ["intermediate", "advanced"])
def test_monotone_nan_only_split_and_2bin_edge_cases(device, method):
    """Test NaN-only branches (including continuation/reset_parameter), 2-bin NaN features, and quantized grad."""
    # 1. Exact 9-row Cartesian product {0,1,2} x {0,1,NaN} that exercises a NaN-only branch
    # disjoint from finite values; must allow a valid 5th leaf and pass existing-tree validation.
    X9 = np.array(
        [[x0, x1] for x0 in (0.0, 1.0, 2.0) for x1 in (0.0, 1.0, np.nan)],
        dtype=np.float64,
    )
    y9 = np.array([0.0, 2.0, 0.0, 3.0, 3.0, 1.0, 3.0, 3.0, 1.5], dtype=np.float64)
    for num_leaves in (4, 5):
        p9 = {
            "objective": "regression",
            "verbosity": -1,
            "monotone_constraints": [1, 0],
            "monotone_constraints_method": method,
            "num_leaves": num_leaves,
            "min_data_in_leaf": 1,
            "min_data_in_bin": 1,
            "num_threads": 1,
            "device_type": device,
        }
        b9 = fl.train(p9, fl.Dataset(X9, y9, params={"min_data_in_bin": 1}), 1)
        assert _max_monotone_violation(b9, [1, 0], [[0.0, 0.0], [0.0, 1.0], [0.0, np.nan]]) <= 1e-9
        # Clearing and restoring monotone constraints must accept the valid trained tree.
        copy_b = fl.Booster(model_str=b9.model_to_string())
        copy_b.reset_parameter({"monotone_constraints": [0, 0]})
        copy_b.reset_parameter({"monotone_constraints": [1, 0]})

    # 2. 2-bin NaN feature (constant finite value + NaN => num_bin == 2) + quantized grad on CUDA.
    r = np.random.RandomState(77)
    X2 = np.column_stack([r.randn(400), np.where(r.rand(400) < 0.3, np.nan, 1.0)])
    y2 = X2[:, 0] + np.where(np.isnan(X2[:, 1]), 1.5, -0.5) + 0.3 * r.randn(400)
    p2 = {
        "objective": "regression",
        "verbosity": -1,
        "monotone_constraints": [1, 0],
        "monotone_constraints_method": method,
        "use_quantized_grad": device == "cuda",
        "num_threads": 1,
        "device_type": device,
        "seed": 77,
    }
    b2 = fl.train(p2, fl.Dataset(X2, y2), 15)
    assert _max_monotone_violation(b2, [1, 0], [[0.0, 1.0], [0.0, np.nan]]) <= 1e-9


@pytest.mark.parametrize("device", _DEVICES)
def test_monotone_no_missing_behavior_preserved(device):
    """Without missing values, intermediate and advanced preserve accuracy and outperform basic on non-monotone terms."""
    r = np.random.RandomState(55)
    X = r.randn(1200, 3)
    y = 0.8 * X[:, 0] + np.sin(2.5 * X[:, 1]) + 0.7 * X[:, 2] ** 2 + 0.3 * r.randn(1200)
    X_tr, y_tr = X[:900], y[:900]
    X_va, y_va = X[900:], y[900:]
    mc = [1, 0, 0]

    preds = {}
    for method in ("basic", "intermediate", "advanced"):
        p = {
            "objective": "regression",
            "verbosity": -1,
            "monotone_constraints": mc,
            "monotone_constraints_method": method,
            "num_threads": 1,
            "device_type": device,
            "seed": 55,
        }
        b = fl.train(p, fl.Dataset(X_tr, y_tr), 30)
        assert _max_monotone_violation(b, mc, [[0.0, 0.0, 0.0], [0.0, 1.0, -1.0]]) <= 1e-9
        preds[method] = b.predict(X_va)

    mse_basic = float(np.mean((preds["basic"] - y_va) ** 2))
    mse_inter = float(np.mean((preds["intermediate"] - y_va) ** 2))
    mse_adv = float(np.mean((preds["advanced"] - y_va) ** 2))
    assert not np.allclose(preds["basic"], preds["intermediate"])
    assert not np.allclose(preds["basic"], preds["advanced"])
    assert mse_inter <= mse_basic * 1.05
    assert mse_adv <= mse_basic * 1.05
