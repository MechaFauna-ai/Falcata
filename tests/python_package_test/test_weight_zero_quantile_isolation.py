# coding: utf-8
"""Regression tests for weight==0 label isolation in quantile/L1/MAPE objectives (issue #1495)."""

import os

import numpy as np
import pytest

import falcata as flc

DEVICES = ["cpu", "cuda"] if os.environ.get("TASK", "") == "cuda" else ["cpu"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("objective", "extra_params"),
    [
        ("regression_l1", {}),
        ("quantile", {"alpha": 0.5}),
        ("quantile", {"alpha": 0.1}),
        ("quantile", {"alpha": 0.9}),
        ("mape", {}),
        ("multi_quantile", {"quantile_alpha": [0.1, 0.5, 0.9]}),
    ],
)
@pytest.mark.parametrize("boost_from_average", [True, False])
def test_weight_zero_labels_do_not_leak_into_percentile_objectives(device, objective, extra_params, boost_from_average):
    """Changing labels only on weight==0 rows must not alter L1, quantile, MAPE, or multi_quantile models."""
    rng = np.random.default_rng(0)
    n = 900
    X = rng.normal(size=(n, 5)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] * X[:, 2] + 0.4 * rng.normal(size=n) + 5.0).astype(np.float32)
    weight = rng.uniform(0.25, 2.5, size=n).astype(np.float32)
    weight[::3] = 0.0
    other = y.copy()
    other[::3] = float(y.max()) + 100.0

    params = {
        "objective": objective,
        "device_type": device,
        "boost_from_average": boost_from_average,
        "num_leaves": 15,
        "deterministic": True,
        "seed": 7,
        "verbosity": -1,
        "num_threads": 2,
        **extra_params,
    }
    a = flc.train(params, flc.Dataset(X, y, weight=weight, params=params), num_boost_round=20).predict(X)
    b = flc.train(params, flc.Dataset(X, other, weight=weight, params=params), num_boost_round=20).predict(X)
    np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["regression_l1", "quantile", "mape"])
def test_weight_zero_tied_labels_and_unequal_weights_invariant(device, objective):
    """Tied positive-weight labels with unequal weights must remain invariant to weight==0 labels."""
    rng = np.random.default_rng(42)
    n = 600
    X = rng.normal(size=(n, 3)).astype(np.float32)
    # Discrete tied values + unequal weights (< 1 and >= 1) stress tie-breaking inside weighted sort.
    y = rng.choice([2.0, 4.0, 6.0, 8.0], size=n).astype(np.float32)
    weight = rng.choice([0.0, 0.5, 2.0], size=n, p=[0.4, 0.3, 0.3]).astype(np.float32)
    other = np.where(weight == 0.0, rng.choice([-50.0, 4.0, 50.0], size=n), y).astype(np.float32)

    params = {
        "objective": objective,
        "alpha": 0.3,
        "device_type": device,
        "boost_from_average": True,
        "num_leaves": 7,
        "deterministic": True,
        "seed": 11,
        "verbosity": -1,
        "num_threads": 2,
    }
    a = flc.train(params, flc.Dataset(X, y, weight=weight, params=params), num_boost_round=12).predict(X)
    b = flc.train(params, flc.Dataset(X, other, weight=weight, params=params), num_boost_round=12).predict(X)
    np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["regression_l1", "quantile", "mape"])
def test_weight_zero_all_zero_leaf_and_dataset_returns_zero(device, objective):
    """When all rows have weight==0, initial score and leaf updates must stay 0 regardless of labels."""
    rng = np.random.default_rng(13)
    n = 200
    X = rng.normal(size=(n, 3)).astype(np.float32)
    y1 = rng.uniform(10.0, 20.0, size=n).astype(np.float32)
    y2 = rng.uniform(100.0, 200.0, size=n).astype(np.float32)
    zeros = np.zeros(n, dtype=np.float32)

    params = {
        "objective": objective,
        "alpha": 0.7,
        "device_type": device,
        "boost_from_average": True,
        "num_leaves": 7,
        "min_sum_hessian_in_leaf": 0.0,
        "deterministic": True,
        "seed": 3,
        "verbosity": -1,
        "num_threads": 2,
    }
    p1 = flc.train(params, flc.Dataset(X, y1, weight=zeros, params=params), num_boost_round=5).predict(X)
    p2 = flc.train(params, flc.Dataset(X, y2, weight=zeros, params=params), num_boost_round=5).predict(X)
    np.testing.assert_allclose(p1, 0.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(p2, 0.0, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("boosting", ["gbdt", "rf"])
def test_weight_zero_with_bagging_and_rf(device, boosting):
    """Zero-weight label isolation holds under bagging and random forests."""
    rng = np.random.default_rng(99)
    n = 700
    X = rng.normal(size=(n, 4)).astype(np.float32)
    y = (2.0 * X[:, 0] - X[:, 1] + 5.0 + 0.3 * rng.normal(size=n)).astype(np.float32)
    weight = np.ones(n, dtype=np.float32)
    weight[::2] = 0.0
    other = np.where(weight == 0.0, 500.0, y).astype(np.float32)

    params = {
        "boosting": boosting,
        "objective": "quantile",
        "alpha": 0.25,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "bagging_seed": 5,
        "device_type": device,
        "boost_from_average": True,
        "num_leaves": 7,
        "deterministic": True,
        "seed": 5,
        "verbosity": -1,
        "num_threads": 2,
    }
    a = flc.train(params, flc.Dataset(X, y, weight=weight, params=params), num_boost_round=10).predict(X)
    b = flc.train(params, flc.Dataset(X, other, weight=weight, params=params), num_boost_round=10).predict(X)
    np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_weight_zero_tied_unequal_weights_matches_cpu_stable_sort(device):
    """CUDA weighted percentile must match CPU std::stable_sort on tied labels with unequal weights."""
    X = np.zeros((5, 1), dtype=np.float32)
    y = np.array([10.0, 1.0, 1.0, 2.0, 2.0], dtype=np.float32)
    weight = np.array([0.0, 1.0, 1.0, 1.0, 2.0], dtype=np.float32)
    params = {
        "objective": "regression_l1",
        "device_type": device,
        "boost_from_average": True,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "learning_rate": 0.1,
        "deterministic": True,
        "seed": 1,
        "verbosity": -1,
        "num_threads": 1,
    }
    booster = flc.train(params, flc.Dataset(X, y, weight=weight, params=params), num_boost_round=1)
    # Init score is weighted median of (1,w=1),(1,w=1),(2,w=1),(2,w=2) = 1.5; residual median is 0.0.
    np.testing.assert_allclose(booster.predict(X), 1.5, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["regression_l1", "quantile", "mape"])
def test_weight_zero_mixed_tree_all_zero_leaf_isolation(device, objective):
    """A split tree with an actual all-zero-weight leaf must renew that leaf to 0 regardless of its labels."""
    # Oblivious depth-2 tree with an asymmetric sign pattern across quadrants:
    # q00 (-1,-1): y=2, q01 (-1,+1): y=10, q10 (+1,-1): y=10 (all weight=1), q11 (+1,+1): weight=0.
    # Both x0 and x1 yield strictly positive split gain for L1, quantile, and MAPE, guaranteeing that
    # quadrant q11 becomes a leaf containing only weight==0 rows.
    n_q00 = 40
    n_q = 30
    q00 = np.column_stack([np.full(n_q00, -1.0), np.full(n_q00, -1.0)])
    q01 = np.column_stack([np.full(n_q, -1.0), np.full(n_q, 1.0)])
    q10 = np.column_stack([np.full(n_q, 1.0), np.full(n_q, -1.0)])
    q11 = np.column_stack([np.full(n_q, 1.0), np.full(n_q, 1.0)])
    X = np.vstack([q00, q01, q10, q11]).astype(np.float32)
    y_pos = np.concatenate(
        [
            np.full(n_q00, 2.0, dtype=np.float32),
            np.full(n_q, 10.0, dtype=np.float32),
            np.full(n_q, 12.0, dtype=np.float32),
        ]
    )
    y_a = np.concatenate([y_pos, np.full(n_q, 15.0, dtype=np.float32)])
    y_b = np.concatenate([y_pos, np.full(n_q, 5000.0, dtype=np.float32)])
    weight = np.concatenate([np.ones(n_q00 + 2 * n_q, dtype=np.float32), np.zeros(n_q, dtype=np.float32)])

    params = {
        "objective": objective,
        "alpha": 0.4,
        "device_type": device,
        "tree_growth": "oblivious",
        "max_depth": 2,
        "boost_from_average": True,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "deterministic": True,
        "seed": 7,
        "verbosity": -1,
        "num_threads": 2,
        "strict_params": True,
    }
    booster_a = flc.train(params, flc.Dataset(X, y_a, weight=weight, params=params), num_boost_round=3)
    booster_b = flc.train(params, flc.Dataset(X, y_b, weight=weight, params=params), num_boost_round=3)

    # Confirm the tree actually grew a leaf containing only weight==0 rows.
    leaf_ids = booster_a.predict(X, pred_leaf=True)[:, 0]
    has_all_zero_weight_leaf = any(
        np.any(leaf_ids == lid) and float(weight[leaf_ids == lid].sum()) == 0.0 for lid in np.unique(leaf_ids)
    )
    assert has_all_zero_weight_leaf, "Fixture failed to produce an all-zero-weight leaf"

    p_a = booster_a.predict(X)
    p_b = booster_b.predict(X)
    np.testing.assert_allclose(p_a, p_b, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["regression_l1", "quantile", "mape"])
def test_weight_zero_honest_trees_isolation(device, objective):
    """Honest trees must ignore weight==0 estimation rows and back off when an estimation leaf has only weight==0 rows."""
    rng = np.random.default_rng(123)
    n = 400
    X = rng.normal(size=(n, 4)).astype(np.float32)
    y = (X[:, 0] * 2.0 - X[:, 1] + 5.0 + 0.3 * rng.normal(size=n)).astype(np.float32)
    weight = rng.uniform(0.5, 2.0, size=n).astype(np.float32)
    weight[::2] = 0.0
    other = np.where(weight == 0.0, 9999.0, y).astype(np.float32)

    params = {
        "objective": objective,
        "alpha": 0.35,
        "device_type": device,
        "boost_from_average": True,
        "honest": True,
        "honest_ratio_leaf_examples": 0.5,
        "num_leaves": 7,
        "min_data_in_leaf": 10,
        "min_sum_hessian_in_leaf": 0.0,
        "deterministic": True,
        "seed": 19,
        "verbosity": -1,
        "num_threads": 2,
        "strict_params": True,
    }
    booster_a = flc.train(params, flc.Dataset(X, y, weight=weight, params=params), num_boost_round=8)
    booster_b = flc.train(params, flc.Dataset(X, other, weight=weight, params=params), num_boost_round=8)
    assert "[honest: 1]" in booster_a.model_to_string()
    np.testing.assert_allclose(booster_a.predict(X), booster_b.predict(X), rtol=0.0, atol=1e-12)

    # Verify ancestor back-off when an honest estimation leaf has only weight==0 rows:
    # With boost_from_average=False (init score 0), q00 has y=-1 (positive gradient) while q01 and q10
    # have y=+10 (negative gradient), so an oblivious depth-2 tree splits on both x0 and x1.
    # Quadrant q11 (x0 > 0, x1 > 0) has only weight==0 rows; its parent (x0 > 0) has estimation rows
    # from q10 (all y=+10), so ancestor back-off gives +10 * 0.5 = +5.0 (rather than 0.0 or -2500.0).
    n_q = 40
    X_bo = np.vstack(
        [
            np.column_stack([np.full(n_q, -1.0), np.full(n_q, -1.0)]),
            np.column_stack([np.full(n_q, -1.0), np.full(n_q, 1.0)]),
            np.column_stack([np.full(n_q, 1.0), np.full(n_q, -1.0)]),
            np.column_stack([np.full(n_q, 1.0), np.full(n_q, 1.0)]),
        ]
    ).astype(np.float32)
    y_bo = np.concatenate(
        [
            np.full(n_q, -1.0, dtype=np.float32),
            np.full(n_q, 10.0, dtype=np.float32),
            np.full(n_q, 10.0, dtype=np.float32),
            np.full(n_q, -5000.0, dtype=np.float32),
        ]
    )
    w_bo = np.concatenate([np.ones(3 * n_q, dtype=np.float32), np.zeros(n_q, dtype=np.float32)])
    bo_params = {
        "objective": objective,
        "alpha": 0.5,
        "device_type": device,
        "tree_growth": "oblivious",
        "max_depth": 2,
        "boost_from_average": False,
        "honest": True,
        "honest_ratio_leaf_examples": 0.5,
        "learning_rate": 0.5,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "deterministic": True,
        "seed": 19,
        "verbosity": -1,
        "num_threads": 2,
        "strict_params": True,
    }
    bo_booster = flc.train(bo_params, flc.Dataset(X_bo, y_bo, weight=w_bo, params=bo_params), num_boost_round=1)
    assert "[honest: 1]" in bo_booster.model_to_string()
    bo_leaves = bo_booster.predict(X_bo, pred_leaf=True)[:, 0]
    zero_leaf = int(bo_leaves[-1])
    assert float(w_bo[bo_leaves == zero_leaf].sum()) == 0.0
    q11_pred = float(bo_booster.predict(X_bo[-1:])[0])
    np.testing.assert_allclose(q11_pred, 5.0, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_mape_extreme_scale_positive_weights_not_dropped(device):
    """Positive MAPE weights that would underflow label_weight_ in float32 must still be preserved on CPU and CUDA."""
    X = np.zeros((10, 2), dtype=np.float32)
    y = np.full(10, 1e30, dtype=np.float32)
    w = np.full(10, 1e-20, dtype=np.float32)
    params = {
        "objective": "mape",
        "device_type": device,
        "boost_from_average": True,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "verbosity": -1,
        "num_threads": 1,
        "strict_params": True,
    }
    pred = flc.train(params, flc.Dataset(X, y, weight=w, params=params), num_boost_round=1).predict(X)
    np.testing.assert_allclose(pred, 1e30, rtol=1e-5, atol=0.0)

    # Underflow clamp (denorm_min) must never exceed a representable subnormal positive weight:
    # labels [1e20, 1e30] with equal weights 1e-20 give effective weights [~1e-40, denorm_min],
    # so the weighted median must stay 1e20 rather than flipping to 1e30.
    X2 = np.zeros((2, 2), dtype=np.float32)
    y2 = np.array([1e20, 1e30], dtype=np.float32)
    w2 = np.array([1e-20, 1e-20], dtype=np.float32)
    pred2 = flc.train(params, flc.Dataset(X2, y2, weight=w2, params=params), num_boost_round=1).predict(X2)
    np.testing.assert_allclose(pred2, 1e20, rtol=1e-5, atol=0.0)


@pytest.mark.parametrize("device", DEVICES)
def test_mape_tied_magnitude_median_parity(device):
    """MAPE median must preserve float32 label_weight_ tie semantics identically across CPU and CUDA."""
    X = np.zeros((10, 2), dtype=np.float32)
    y = np.array([-10.0] * 4 + [10.0] * 6, dtype=np.float32)
    params = {
        "objective": "mape",
        "device_type": device,
        "boost_from_average": True,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "verbosity": -1,
        "num_threads": 1,
        "strict_params": True,
    }
    pred = flc.train(params, flc.Dataset(X, y, params=params), num_boost_round=1).predict(X)
    np.testing.assert_allclose(pred, 10.0, rtol=0.0, atol=1e-5)
