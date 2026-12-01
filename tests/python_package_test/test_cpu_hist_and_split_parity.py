"""Tests for CPU DenseBin const-hessian histogram, AVX2 Subtract, and zero-alloc split paths."""

import numpy as np
import pytest

import falcata as flc


def _make_regression_data(
    n: int = 4000, p: int = 32, max_distinct: int | None = None, seed: int = 123
):
    rng = np.random.default_rng(seed)
    if max_distinct is None:
        X = rng.standard_normal((n, p)).astype(np.float32)
    else:
        X = rng.integers(0, max_distinct, size=(n, p)).astype(np.float32)
    y = (
        1.5 * X[:, 0]
        - 1.2 * X[:, 1]
        + 0.7 * X[:, 2] * X[:, 3]
        + rng.standard_normal(n) * 0.25
    ).astype(np.float32)
    return X, y


@pytest.mark.parametrize(
    "force_col_wise,force_row_wise", [(True, False), (False, True)]
)
@pytest.mark.parametrize("max_bin,max_distinct", [(15, 12), (255, None)])
@pytest.mark.parametrize("colsample_bynode", [0.5, 1.0])
@pytest.mark.parametrize("feature_fraction", [0.5, 1.0])
def test_cpu_l2_regression_deterministic_and_accurate(
    force_col_wise,
    force_row_wise,
    max_bin,
    max_distinct,
    colsample_bynode,
    feature_fraction,
):
    X, y = _make_regression_data(n=3000, p=24, max_distinct=max_distinct, seed=7)
    params = {
        "objective": "regression",
        "device_type": "cpu",
        "force_col_wise": force_col_wise,
        "force_row_wise": force_row_wise,
        "num_leaves": 31,
        "max_bin": max_bin,
        "feature_fraction": feature_fraction,
        "feature_fraction_bynode": colsample_bynode,
        "learning_rate": 0.1,
        "verbosity": -1,
        "seed": 42,
        "num_threads": 4,
    }
    ds = flc.Dataset(
        X, label=y, params={"device_type": "cpu", "max_bin": max_bin}
    ).construct()
    m1 = flc.train(params, ds, num_boost_round=12)
    m2 = flc.train(params, ds, num_boost_round=12)
    assert m1.model_to_string() == m2.model_to_string()
    preds = m1.predict(X)
    assert np.all(np.isfinite(preds))
    assert np.sqrt(np.mean((preds - y) ** 2)) < np.std(y) * 0.75


@pytest.mark.parametrize("cat_random_search", [0, 8])
@pytest.mark.parametrize("colsample_bynode", [0.5, 1.0])
def test_cpu_categorical_low_and_high_card(cat_random_search, colsample_bynode):
    rng = np.random.default_rng(99)
    n = 4000
    X_num = rng.standard_normal((n, 10)).astype(np.float32)
    # Mix of low-card (one-hot <=4), medium-card (16..32), and high-card (80)
    cards = [3, 4, 16, 24, 32, 64, 80]
    X_cat = np.column_stack(
        [rng.integers(0, c, size=n).astype(np.float32) for c in cards]
    )
    X = np.hstack([X_num, X_cat])
    cat_cols = list(range(10, 10 + len(cards)))
    logits = (
        X_num[:, 0]
        - 0.8 * X_num[:, 1]
        + ((X_cat[:, 0] == 1).astype(np.float32) - 0.5) * 1.2
        + ((X_cat[:, 3] % 4) - 1.5) * 0.6
        + ((X_cat[:, 6] % 5) - 2.0) * 0.4
    )
    y = (logits + rng.standard_normal(n) * 0.5 > 0).astype(np.float32)

    params = {
        "objective": "binary",
        "device_type": "cpu",
        "force_col_wise": True,
        "num_leaves": 31,
        "feature_fraction_bynode": colsample_bynode,
        "cat_random_search": cat_random_search,
        "learning_rate": 0.1,
        "verbosity": -1,
        "seed": 42,
        "num_threads": 4,
    }
    ds = flc.Dataset(
        X, label=y, categorical_feature=cat_cols, params={"device_type": "cpu"}
    ).construct()
    m1 = flc.train(params, ds, num_boost_round=15)
    m2 = flc.train(params, ds, num_boost_round=15)
    assert m1.model_to_string() == m2.model_to_string()
    preds = m1.predict(X)
    assert np.all(np.isfinite(preds))
    assert np.mean((preds > 0.5) == y) > 0.78


@pytest.mark.parametrize(
    "extra_params",
    [
        {"zero_as_missing": True},
        {"lambda_l1": 1.5, "lambda_l2": 2.0, "max_delta_step": 0.5},
        {"path_smooth": 5.0, "lambda_l1": 0.5, "lambda_l2": 1.0},
        {"extra_trees": True, "lambda_l2": 1.0},
        {
            "monotone_constraints": [1, -1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            "monotone_constraints_method": "advanced",
        },
        {
            "interaction_constraints": [[0, 1, 2], [3, 4, 5, 6]],
            "feature_fraction_bynode": 1.0,
        },
        {
            "interaction_constraints": [[0, 1, 2], [3, 4, 5, 6]],
            "feature_fraction_bynode": 0.5,
        },
    ],
)
def test_cpu_missing_monotone_regularization_and_constraints(extra_params):
    rng = np.random.default_rng(2026)
    n, p = 3000, 12
    X = rng.standard_normal((n, p)).astype(np.float32)
    X[rng.random((n, p)) < 0.08] = np.nan
    X[rng.random((n, p)) < 0.08] = 0.0
    y = (
        np.nan_to_num(X[:, 0]) * 1.4
        - np.nan_to_num(X[:, 1]) * 1.1
        + np.nan_to_num(X[:, 3]) * 0.8
        + rng.standard_normal(n) * 0.3
    ).astype(np.float32)

    ds_params = {
        "device_type": "cpu",
        "zero_as_missing": extra_params.get("zero_as_missing", False),
    }
    params = {
        "objective": "regression",
        "device_type": "cpu",
        "force_col_wise": True,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "verbosity": -1,
        "seed": 42,
        "num_threads": 4,
    }
    params.update(extra_params)

    ds = flc.Dataset(X, label=y, params=ds_params).construct()
    m1 = flc.train(params, ds, num_boost_round=12)
    m2 = flc.train(params, ds, num_boost_round=12)
    assert m1.model_to_string() == m2.model_to_string()
    assert np.all(np.isfinite(m1.predict(X)))


@pytest.mark.parametrize("max_bin,max_distinct", [(15, 12), (255, None)])
def test_cpu_l2_colwise_matches_rowwise_const_hessian(max_bin, max_distinct):
    """Verify DenseBin double-count col-wise histograms match row-wise MultiValBin."""
    X, y = _make_regression_data(n=3000, p=20, max_distinct=max_distinct, seed=2026)
    base_params = {
        "objective": "regression",
        "device_type": "cpu",
        "num_leaves": 31,
        "max_bin": max_bin,
        "learning_rate": 0.1,
        "verbosity": -1,
        "seed": 42,
        "deterministic": True,
        "num_threads": 1,
    }
    ds_col = flc.Dataset(
        X,
        label=y,
        params={"device_type": "cpu", "force_col_wise": True, "max_bin": max_bin},
    ).construct()
    ds_row = flc.Dataset(
        X,
        label=y,
        params={"device_type": "cpu", "force_row_wise": True, "max_bin": max_bin},
    ).construct()
    m_col = flc.train(
        {**base_params, "force_col_wise": True}, ds_col, num_boost_round=12
    )
    m_row = flc.train(
        {**base_params, "force_row_wise": True}, ds_row, num_boost_round=12
    )
    np.testing.assert_allclose(
        m_col.predict(X), m_row.predict(X), rtol=1e-12, atol=1e-12
    )
