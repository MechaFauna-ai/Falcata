"""Correctness and bit-exactness tests for CPU LinearTreeLearner normal-equation accumulation and reduction."""

import hashlib

import numpy as np
import pytest

import falcata as flc


def _make_dataset(objective, rows=2500, cols=12, seed=0, with_nan=False, with_const=False):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((rows, cols)).astype(np.float32)
    if with_const:
        X[:, cols - 1] = 3.25
    signal = 1.8 * X[:, 0] - 1.1 * X[:, 1] + 0.7 * X[:, 2] * X[:, 3] + 0.4 * np.sin(X[:, 4])
    if objective == "regression":
        y = (signal + 0.2 * rng.standard_normal(rows)).astype(np.float32)
    elif objective == "binary":
        y = (signal > 0.0).astype(np.float32)
    elif objective == "multiclass":
        qs = np.quantile(signal, [1 / 3, 2 / 3])
        y = np.digitize(signal, qs).astype(np.float32)
    else:
        raise ValueError(objective)
    if with_nan:
        mask = rng.random((rows, cols)) < 0.04
        X[mask] = np.nan
    return X, y


@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("num_leaves", [15, 31, 63, 127])
@pytest.mark.parametrize("linear_lambda", [0.0, 0.01, 1.0])
def test_linear_tree_objectives_leaves_lambda_repeatable(objective, num_leaves, linear_lambda):
    X, y = _make_dataset(objective, rows=2400, cols=10, seed=11)
    params = {
        "device_type": "cpu",
        "objective": objective,
        "linear_tree": True,
        "num_leaves": num_leaves,
        "linear_lambda": linear_lambda,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "num_threads": 4,
        "seed": 7,
        "verbosity": -1,
    }
    if objective == "multiclass":
        params["num_class"] = 3

    ds1 = flc.Dataset(X, label=y, params=params, free_raw_data=False)
    ds2 = flc.Dataset(X, label=y, params=params, free_raw_data=False)
    b1 = flc.train(params, ds1, num_boost_round=5)
    b2 = flc.train(params, ds2, num_boost_round=5)

    s1 = b1.model_to_string()
    s2 = b2.model_to_string()
    assert hashlib.md5(s1.encode()).hexdigest() == hashlib.md5(s2.encode()).hexdigest()

    p1 = b1.predict(X[:500], raw_score=True, num_threads=4)
    p2 = b2.predict(X[:500], raw_score=True, num_threads=4)
    assert np.isfinite(p1).all()
    np.testing.assert_array_equal(p1, p2)


@pytest.mark.parametrize("max_depth", [-1, 6])
@pytest.mark.parametrize("with_nan", [False, True])
@pytest.mark.parametrize("bagging_fraction", [1.0, 0.7])
@pytest.mark.parametrize("num_threads", [1, 8])
def test_linear_tree_depth_nan_bagging_const_threads(max_depth, with_nan, bagging_fraction, num_threads):
    X, y = _make_dataset("regression", rows=2500, cols=12, seed=23, with_nan=with_nan, with_const=True)
    params = {
        "device_type": "cpu",
        "objective": "regression",
        "linear_tree": True,
        "num_leaves": 31,
        "max_depth": max_depth,
        "linear_lambda": 0.01,
        "min_data_in_leaf": 10,
        "bagging_fraction": bagging_fraction,
        "bagging_freq": 1 if bagging_fraction < 1.0 else 0,
        "bagging_seed": 19,
        "num_threads": num_threads,
        "seed": 19,
        "verbosity": -1,
    }
    b1 = flc.train(params, flc.Dataset(X, label=y, params=params), num_boost_round=6)
    b2 = flc.train(params, flc.Dataset(X, label=y, params=params), num_boost_round=6)
    assert b1.model_to_string() == b2.model_to_string()
    p1 = b1.predict(X, raw_score=True, num_threads=num_threads)
    p2 = b2.predict(X, raw_score=True, num_threads=num_threads)
    assert np.isfinite(p1).all()
    np.testing.assert_array_equal(p1, p2)


@pytest.mark.parametrize("with_nan", [False, True])
def test_linear_tree_deterministic_matches_across_threads(with_nan):
    X, y = _make_dataset("regression", rows=2500, cols=10, seed=31, with_nan=with_nan, with_const=True)
    base_params = {
        "device_type": "cpu",
        "objective": "regression",
        "linear_tree": True,
        "num_leaves": 31,
        "linear_lambda": 0.01,
        "min_data_in_leaf": 10,
        "deterministic": True,
        "force_row_wise": True,
        "seed": 5,
        "verbosity": -1,
    }
    b1 = flc.train({**base_params, "num_threads": 1}, flc.Dataset(X, label=y, params=base_params), num_boost_round=6)
    b8 = flc.train({**base_params, "num_threads": 8}, flc.Dataset(X, label=y, params=base_params), num_boost_round=6)
    assert b1.model_to_string().split("parameters:")[0] == b8.model_to_string().split("parameters:")[0]
    np.testing.assert_array_equal(
        b1.predict(X, raw_score=True, num_threads=1),
        b8.predict(X, raw_score=True, num_threads=8),
    )


def _collect_leaves(node, out):
    if "leaf_index" in node:
        out[node["leaf_index"]] = node
    else:
        _collect_leaves(node["left_child"], out)
        _collect_leaves(node["right_child"], out)


def test_linear_tree_matches_numpy_normal_equations():
    """Verify multi-threaded (>1024 rows) normal equations match direct NumPy ridge regression per leaf."""
    rng = np.random.default_rng(123)
    X = rng.standard_normal((3000, 4)).astype(np.float32)
    y = (2.5 * X[:, 0] - 1.5 * X[:, 1] + 0.8 * X[:, 2] * X[:, 3] - 0.5).astype(np.float32)
    lam = 0.05
    lr = 0.1
    params = {
        "device_type": "cpu",
        "objective": "regression",
        "linear_tree": True,
        "num_leaves": 15,
        "linear_lambda": lam,
        "learning_rate": lr,
        "min_data_in_leaf": 20,
        "num_threads": 4,
        "verbosity": -1,
    }
    bst = flc.train(params, flc.Dataset(X, label=y, params=params), num_boost_round=2)
    # Gradients entering tree 1 for L2 regression are (pred_tree0 - y), hessians are 1.0.
    pred0 = bst.predict(X, start_iteration=0, num_iteration=1, num_threads=4)
    grad = (pred0 - y).astype(np.float32).astype(np.float64)
    leaf_ids = bst.predict(X, start_iteration=1, num_iteration=1, pred_leaf=True, num_threads=4).ravel()

    leaves = {}
    _collect_leaves(bst.dump_model()["tree_info"][1]["tree_structure"], leaves)
    assert len(leaves) > 1
    checked_linear = 0
    for leaf_idx, node in leaves.items():
        feats = node["leaf_features"]
        if not feats:
            continue
        rows = leaf_ids == leaf_idx
        Xl = np.column_stack([X[rows, f].astype(np.float64) for f in feats] + [np.ones(int(rows.sum()))])
        gl = grad[rows]
        xthx = Xl.T @ Xl
        for k in range(len(feats)):
            xthx[k, k] += lam
        xtg = Xl.T @ gl
        expected = -np.linalg.solve(xthx, xtg) * lr
        actual = np.array(list(node["leaf_coeff"]) + [node["leaf_const"]], dtype=np.float64)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
        checked_linear += 1
    assert checked_linear >= 4
