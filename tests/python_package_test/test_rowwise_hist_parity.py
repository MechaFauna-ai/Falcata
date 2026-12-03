# coding: utf-8
"""Parity and determinism tests for row-wise histogram fusion and sparse SIMD."""

import numpy as np
import pytest
from scipy import sparse

import falcata as flc


def _make_dense_data(n_rows, n_cols, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_rows, n_cols)).astype(np.float32)
    signal = X[:, 0] * 1.5 - X[:, 1] * 0.8 + 0.4 * X[:, 2] + rng.normal(0, 0.3, n_rows)
    y_reg = signal.astype(np.float32)
    y_bin = (signal > 0).astype(np.float32)
    y_mc = np.clip(np.digitize(signal, [-0.5, 0.5]), 0, 2).astype(np.float32)
    return X, y_reg, y_bin, y_mc


def _make_sparse_data(n_rows, n_cols, nnz_per_row=6, seed=42):
    rng = np.random.default_rng(seed)
    indptr = np.arange(0, (n_rows + 1) * nnz_per_row, nnz_per_row, dtype=np.int32)
    stride = n_cols // nnz_per_row
    col_buckets = np.arange(0, nnz_per_row * stride, stride, dtype=np.int32)
    offsets = rng.integers(0, stride, size=(n_rows, nnz_per_row), dtype=np.int32)
    indices = (col_buckets[None, :] + offsets).ravel()
    data = rng.standard_normal(n_rows * nnz_per_row).astype(np.float32)
    X = sparse.csr_matrix((data, indices, indptr), shape=(n_rows, n_cols))
    signal = np.asarray(X[:, :4].sum(axis=1)).ravel() + rng.normal(0, 0.3, n_rows)
    y_reg = signal.astype(np.float32)
    y_bin = (signal > 0).astype(np.float32)
    return X, y_reg, y_bin


@pytest.mark.parametrize("n_rows", [120, 4000])
@pytest.mark.parametrize(
    ("case_name", "objective", "extra"),
    [
        ("l2", "regression", {}),
        ("binary", "binary", {}),
        ("multiclass", "multiclass", {"num_class": 3}),
        ("4bit", "binary", {"max_bin": 15}),
        (
            "bagged",
            "binary",
            {"bagging_fraction": 0.7, "bagging_freq": 1, "bagging_seed": 7},
        ),
        ("subcol", "binary", {"feature_fraction": 0.4, "feature_fraction_seed": 11}),
        (
            "subrow_subcol",
            "binary",
            {
                "bagging_fraction": 0.7,
                "bagging_freq": 1,
                "bagging_seed": 7,
                "feature_fraction": 0.4,
                "feature_fraction_seed": 11,
            },
        ),
    ],
)
def test_rowwise_dense_deterministic_and_colwise_parity(n_rows, case_name, objective, extra):
    X, y_reg, y_bin, y_mc = _make_dense_data(n_rows, 24)
    y = y_reg if objective == "regression" else (y_mc if objective == "multiclass" else y_bin)

    base_params = {
        "device_type": "cpu",
        "objective": objective,
        "num_leaves": 31,
        "min_data_in_leaf": 5,
        "learning_rate": 0.1,
        "deterministic": True,
        "seed": 42,
        "verbose": -1,
        **extra,
    }

    # Row-wise must be 100% bit-for-bit reproducible across repeated runs with same threads
    p_rw = {**base_params, "force_row_wise": True, "num_threads": 4}
    m1 = flc.train(p_rw, flc.Dataset(X, label=y, params=p_rw), num_boost_round=10)
    m2 = flc.train(p_rw, flc.Dataset(X, label=y, params=p_rw), num_boost_round=10)
    assert m1.model_to_string() == m2.model_to_string()
    np.testing.assert_array_equal(m1.predict(X[:100]), m2.predict(X[:100]))

    # And closely agree with column-wise training
    p_cw = {**base_params, "force_col_wise": True, "num_threads": 4}
    m_cw = flc.train(p_cw, flc.Dataset(X, label=y, params=p_cw), num_boost_round=10)
    np.testing.assert_allclose(m1.predict(X[:100]), m_cw.predict(X[:100]), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("n_rows", [120, 4000])
@pytest.mark.parametrize(
    ("objective", "extra"),
    [
        ("binary", {}),
        ("regression", {}),
        ("binary", {"bagging_fraction": 0.7, "bagging_freq": 1, "bagging_seed": 7}),
        ("binary", {"feature_fraction": 0.4, "feature_fraction_seed": 11}),
        (
            "binary",
            {
                "bagging_fraction": 0.7,
                "bagging_freq": 1,
                "bagging_seed": 7,
                "feature_fraction": 0.4,
                "feature_fraction_seed": 11,
            },
        ),
    ],
)
def test_rowwise_sparse_multival_deterministic_and_colwise_parity(n_rows, objective, extra):
    X, y_reg, y_bin = _make_sparse_data(n_rows, 60, nnz_per_row=6)
    y = y_reg if objective == "regression" else y_bin

    base_params = {
        "device_type": "cpu",
        "objective": objective,
        "num_leaves": 31,
        "min_data_in_leaf": 5,
        "learning_rate": 0.1,
        "deterministic": True,
        "seed": 42,
        "verbose": -1,
        **extra,
    }

    p_rw = {**base_params, "force_row_wise": True, "num_threads": 4}
    m1 = flc.train(p_rw, flc.Dataset(X, label=y, params=p_rw), num_boost_round=10)
    m2 = flc.train(p_rw, flc.Dataset(X, label=y, params=p_rw), num_boost_round=10)
    assert m1.model_to_string() == m2.model_to_string()
    np.testing.assert_array_equal(m1.predict(X[:100]), m2.predict(X[:100]))

    p_cw = {**base_params, "force_col_wise": True, "num_threads": 4}
    m_cw = flc.train(p_cw, flc.Dataset(X, label=y, params=p_cw), num_boost_round=10)
    np.testing.assert_allclose(m1.predict(X[:100]), m_cw.predict(X[:100]), rtol=1e-4, atol=1e-4)
