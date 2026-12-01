"""Tests for O(N) radix-select PercentileDevice/PercentileGlobal and async RenewTreeOutput on CUDA."""

from os import getenv

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(getenv("TASK", "") != "cuda", reason="CUDA-only regression test")


def _leaf_values(node, out):
    if "leaf_index" in node:
        out[node["leaf_index"]] = node["leaf_value"]
    else:
        _leaf_values(node["left_child"], out)
        _leaf_values(node["right_child"], out)
    return out


def _exact_desc_percentile(vals: np.ndarray, alpha: float) -> float:
    """Exact replica of unweighted PercentileDevice / PercentileGlobalKernel (ASCENDING=false)."""
    n = len(vals)
    if n <= 1:
        return float(vals[0])
    s = np.sort(vals.astype(np.float64))[::-1]
    float_pos = (1.0 - alpha) * float(n - 1)
    pos = int(float_pos) + 1
    if pos < 1:
        return float(s[0])
    if pos >= n:
        return float(s[n - 1])
    bias = float_pos - float(pos - 1)
    v1 = float(s[pos - 1])
    v2 = float(s[pos])
    return float(v1 - (v1 - v2) * bias)


@pytest.mark.parametrize(
    ("objective", "alpha"),
    [
        ("regression_l1", 0.5),
        ("quantile", 0.01),
        ("quantile", 0.1),
        ("quantile", 0.5),
        ("quantile", 0.73),
        ("quantile", 0.9),
        ("quantile", 0.99),
    ],
)
@pytest.mark.parametrize("n_rows", [500, 12000])
def test_cuda_l1_quantile_leaf_outputs_match_exact_percentile(objective, alpha, n_rows):
    rng = np.random.default_rng(123)
    X = rng.standard_normal((n_rows, 8), dtype=np.float32)
    y = (0.7 * X[:, 0] - 0.4 * X[:, 1] + 0.3 * X[:, 2] * X[:, 3] + rng.standard_normal(n_rows) * 0.5).astype(np.float32)
    lr = 0.25
    params = {
        "objective": objective,
        "device_type": "cuda",
        "num_leaves": 15,
        "learning_rate": lr,
        "boost_from_average": False,
        "seed": 11,
        "verbose": -1,
    }
    if objective == "quantile":
        params["alpha"] = alpha

    booster = flc.train(params, flc.Dataset(X, y, params=params), num_boost_round=1)
    leaves = booster.predict(X, pred_leaf=True).ravel().astype(int)
    leaf_vals = _leaf_values(booster.dump_model()["tree_info"][0]["tree_structure"], {})
    y_f64 = y.astype(np.float64)
    # RegressionQuantileloss stores alpha_ as score_t (float32).
    alpha_f32 = float(np.float32(alpha))
    for leaf_idx, leaf_val in leaf_vals.items():
        rows = leaves == leaf_idx
        expected = lr * _exact_desc_percentile(y_f64[rows], alpha_f32)
        np.testing.assert_allclose(leaf_val, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("objective", ["regression_l1", "quantile"])
@pytest.mark.parametrize("weighted", [False, True])
def test_cuda_l1_quantile_multi_round_deterministic_and_boost_from_avg(objective, weighted):
    rng = np.random.default_rng(77)
    n_rows = 6000  # >4096 to exercise multi-block PercentileGlobal in BoostFromScore
    X = rng.standard_normal((n_rows, 10), dtype=np.float32)
    y = (1.5 * X[:, 0] - 0.8 * X[:, 1] + rng.standard_normal(n_rows) * 0.4).astype(np.float32)
    w = (rng.random(n_rows) * 3.0 + 0.5).astype(np.float32) if weighted else None

    params = {
        "objective": objective,
        "device_type": "cuda",
        "num_leaves": 31,
        "learning_rate": 0.1,
        "boost_from_average": True,
        "seed": 5,
        "verbose": -1,
    }
    if objective == "quantile":
        params["alpha"] = 0.73

    dtrain = flc.Dataset(X, label=y, weight=w, params=params).construct()
    b1 = flc.train(params, dtrain, num_boost_round=10)
    b2 = flc.train(params, dtrain, num_boost_round=10)
    assert b1.model_to_string() == b2.model_to_string()
    np.testing.assert_array_equal(b1.predict(X), b2.predict(X))

    if not weighted:
        # Verify init score (tree 0 bias) matches exact PercentileGlobal(y, alpha)
        alpha = 0.5 if objective == "regression_l1" else 0.73
        expected_init = np.float32(_exact_desc_percentile(y.astype(np.float64), alpha))
        b_const = flc.train(
            {**params, "min_data_in_leaf": n_rows + 1},
            flc.Dataset(X, label=y, params={**params, "min_data_in_leaf": n_rows + 1}),
            num_boost_round=1,
        )
        np.testing.assert_allclose(b_const.predict(X[:5]), float(expected_init), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "label_kind",
    ["constant", "all_negative", "wide_range"],
)
def test_cuda_l1_quantile_edge_label_distributions(label_kind):
    rng = np.random.default_rng(99)
    n_rows = 5000
    X = rng.standard_normal((n_rows, 6), dtype=np.float32)
    if label_kind == "constant":
        y = np.full(n_rows, -17.5, dtype=np.float32)
    elif label_kind == "all_negative":
        y = (-10.0 - np.abs(X[:, 0]) * 5.0 - rng.random(n_rows) * 2.0).astype(np.float32)
    else:
        scales = np.array([1e-12, 1e-6, 1.0, 1e6, 1e12], dtype=np.float32)
        y = (rng.choice(scales, size=n_rows) * rng.choice([-1.0, 1.0], size=n_rows)).astype(np.float32)

    for objective, alpha in [("regression_l1", 0.5), ("quantile", 0.9)]:
        params = {
            "objective": objective,
            "device_type": "cuda",
            "num_leaves": 15,
            "learning_rate": 0.1,
            "seed": 3,
            "verbose": -1,
        }
        if objective == "quantile":
            params["alpha"] = alpha
        booster = flc.train(params, flc.Dataset(X, y, params=params), num_boost_round=5)
        preds = booster.predict(X)
        assert np.all(np.isfinite(preds))
        if label_kind == "constant":
            np.testing.assert_allclose(preds, -17.5, rtol=1e-6, atol=1e-6)
