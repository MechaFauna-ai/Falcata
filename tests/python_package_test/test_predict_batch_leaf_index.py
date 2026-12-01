# coding: utf-8
"""Exact bit-for-bit parity tests for cache-blocked CPU batch leaf-index prediction."""

import hashlib

import numpy as np
import pytest

import falcata as flc


def _inject_edge_values(X: np.ndarray) -> np.ndarray:
    """Inject NaN, -0.0, tiny sub-threshold values (1e-36), and +-inf into a copy of X."""
    out = X.copy()
    nrow, ncol = out.shape
    edge_vals = [0.0, -0.0, 1e-36, -1e-36, 1e-35, -1e-35, np.nan, np.inf, -np.inf]
    for r in range(nrow):
        if r % 3 == 0:
            out[r, r % ncol] = edge_vals[r % len(edge_vals)]
        if r % 5 == 0 and ncol > 1:
            out[r, (r + 1) % ncol] = edge_vals[(r + 3) % len(edge_vals)]
    # Ensure at least one row has every special value explicitly if nrow >= len(edge_vals)
    for idx, val in enumerate(edge_vals):
        if idx < nrow:
            out[idx, idx % ncol] = val
    return out


def _reference_row_by_row(
    booster: flc.Booster,
    X: np.ndarray,
    start_iteration: int = 0,
    num_iteration: int = -1,
):
    """Predict leaf indices one row at a time (forces PredictDenseRow -> PredictLeafIndexInRange)."""
    rows = [
        booster.predict(
            X[i : i + 1],
            pred_leaf=True,
            start_iteration=start_iteration,
            num_iteration=num_iteration,
        )
        for i in range(X.shape[0])
    ]
    return np.vstack(rows)


def _assert_exact_parity(got: np.ndarray, expected: np.ndarray) -> None:
    assert got.dtype == expected.dtype == np.int32
    assert got.shape == expected.shape
    np.testing.assert_array_equal(got, expected)
    got_sha = hashlib.sha256(np.ascontiguousarray(got).tobytes()).hexdigest()
    exp_sha = hashlib.sha256(np.ascontiguousarray(expected).tobytes()).hexdigest()
    assert got_sha == exp_sha


@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nrow", [1, 3, 4, 7, 64])
def test_pred_leaf_batch_objectives_dtypes_and_edge_values(objective, dtype, nrow):
    rng = np.random.default_rng(101)
    n_train, ncol = 400, 16
    X_train = rng.standard_normal((n_train, ncol))
    params = {
        "objective": objective,
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.1,
        "verbose": -1,
        "num_threads": 2,
        "seed": 7,
    }
    if objective == "regression":
        y = X_train[:, 0] - 0.5 * X_train[:, 1] + 0.1 * rng.standard_normal(n_train)
    elif objective == "binary":
        y = (X_train[:, 0] + X_train[:, 1] > 0.0).astype(np.int32)
    else:
        params["num_class"] = 5
        y = rng.integers(0, 5, size=n_train)

    booster = flc.train(
        params,
        flc.Dataset(X_train, label=y, params={"verbose": -1}),
        num_boost_round=12,
    )

    X_test = _inject_edge_values(rng.standard_normal((nrow, ncol))).astype(dtype)
    expected = _reference_row_by_row(booster, X_test)
    got = booster.predict(X_test, pred_leaf=True)
    _assert_exact_parity(got, expected)

    # Also verify Fortran-contiguous (col-major)
    X_f = np.asfortranarray(X_test)
    got_f = booster.predict(X_f, pred_leaf=True)
    _assert_exact_parity(got_f, expected)

    # Verify start_iteration / num_iteration slices
    for start_it, num_it in [(0, 1), (0, 5), (3, 5), (4, -1)]:
        exp_slice = _reference_row_by_row(
            booster, X_test, start_iteration=start_it, num_iteration=num_it
        )
        got_slice = booster.predict(
            X_test, pred_leaf=True, start_iteration=start_it, num_iteration=num_it
        )
        _assert_exact_parity(got_slice, exp_slice)


def test_pred_leaf_batch_large_nrow_and_500_trees():
    rng = np.random.default_rng(202)
    n_train, ncol = 500, 24
    X_train = rng.standard_normal((n_train, ncol))
    y = X_train[:, 0] * 0.7 - X_train[:, 3] * 0.3 + 0.1 * rng.standard_normal(n_train)
    params = {
        "objective": "regression",
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.05,
        "verbose": -1,
        "num_threads": 4,
        "seed": 11,
    }
    booster = flc.train(
        params,
        flc.Dataset(X_train, label=y, params={"verbose": -1}),
        num_boost_round=500,
    )

    X_test = _inject_edge_values(rng.standard_normal((5000, ncol)))
    got = booster.predict(X_test, pred_leaf=True)
    assert got.shape == (5000, 500)
    # Check deterministic exactness on sampled rows (first 40, middle 20, last 20) against single-row reference
    check_idx = list(range(40)) + list(range(2490, 2510)) + list(range(4980, 5000))
    ref = _reference_row_by_row(booster, X_test[check_idx])
    _assert_exact_parity(got[check_idx], ref)

    # Also verify 1-tree and 5-tree slices on 5000 rows
    for n_trees in (1, 5):
        got_sub = booster.predict(
            X_test, pred_leaf=True, start_iteration=10, num_iteration=n_trees
        )
        ref_sub = _reference_row_by_row(
            booster, X_test[check_idx], start_iteration=10, num_iteration=n_trees
        )
        _assert_exact_parity(got_sub[check_idx], ref_sub)


@pytest.mark.parametrize("ncol", [160, 540])
def test_pred_leaf_batch_wide_features(ncol):
    rng = np.random.default_rng(303 + ncol)
    n_train = 400
    X_train = rng.standard_normal((n_train, ncol))
    y = X_train[:, 0] + 0.5 * X_train[:, ncol - 10] + 0.1 * rng.standard_normal(n_train)
    params = {
        "objective": "regression",
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.1,
        "verbose": -1,
        "num_threads": 4,
        "seed": 19,
    }
    booster = flc.train(
        params,
        flc.Dataset(X_train, label=y, params={"verbose": -1}),
        num_boost_round=40,
    )

    for nrow in (1, 3, 4, 7, 64, 135):
        X_test = _inject_edge_values(rng.standard_normal((nrow, ncol)))
        expected = _reference_row_by_row(booster, X_test)
        got = booster.predict(X_test, pred_leaf=True)
        _assert_exact_parity(got, expected)


def test_pred_leaf_batch_categorical_linear_zero_missing_and_const_trees():
    rng = np.random.default_rng(404)
    n_train, ncol = 400, 10
    X_train = rng.standard_normal((n_train, ncol))
    X_train[:, 0] = rng.integers(0, 6, size=n_train)
    X_train[:, 1] = rng.integers(0, 5, size=n_train)
    y = (
        (X_train[:, 0] >= 3).astype(np.float64)
        + X_train[:, 2] * 0.5
        + 0.1 * rng.standard_normal(n_train)
    )

    X_test = _inject_edge_values(rng.standard_normal((75, ncol)))
    X_test[:, 0] = rng.integers(0, 7, size=75)
    X_test[:, 1] = rng.integers(0, 6, size=75)

    # Mixed categorical + numerical + zero_as_missing (exercises kFlatSimple, kFlatGeneral, kFlatFallback)
    ds_cat = flc.Dataset(
        X_train,
        label=y,
        categorical_feature=[0, 1],
        params={"verbose": -1, "zero_as_missing": True},
    )
    bst_cat = flc.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "min_data_in_leaf": 5,
            "zero_as_missing": True,
            "verbose": -1,
            "num_threads": 4,
            "seed": 23,
        },
        ds_cat,
        num_boost_round=20,
    )
    _assert_exact_parity(
        bst_cat.predict(X_test, pred_leaf=True), _reference_row_by_row(bst_cat, X_test)
    )

    # Linear trees (exercises kFlatFallback for every tree)
    bst_lin = flc.train(
        {
            "objective": "regression",
            "linear_tree": True,
            "num_leaves": 7,
            "min_data_in_leaf": 20,
            "verbose": -1,
            "num_threads": 4,
            "seed": 29,
        },
        flc.Dataset(X_train, label=y, params={"verbose": -1, "linear_tree": True}),
        num_boost_round=10,
    )
    _assert_exact_parity(
        bst_lin.predict(X_test, pred_leaf=True), _reference_row_by_row(bst_lin, X_test)
    )

    # Single-leaf / constant trees (exercises kFlatConst -> leaf index 0)
    ds_const = flc.Dataset(X_train, label=y, params={"verbose": -1})
    const_params = {
        "objective": "regression",
        "min_gain_to_split": 1e9,
        "verbose": -1,
        "num_threads": 4,
    }
    bst_const = flc.train(const_params, ds_const, num_boost_round=1)
    assert bst_const.current_iteration() == 1
    got_const = bst_const.predict(X_test, pred_leaf=True)
    _assert_exact_parity(got_const, _reference_row_by_row(bst_const, X_test))
    assert np.all(got_const == 0)

    # Mixed single-leaf (kFlatConst) + regular (kFlatSimple) trees
    bst_reg = flc.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "min_data_in_leaf": 5,
            "verbose": -1,
            "num_threads": 4,
            "seed": 37,
        },
        flc.Dataset(X_train, label=y, params={"verbose": -1}),
        num_boost_round=6,
        init_model=bst_const,
    )
    assert bst_reg.current_iteration() == 7
    got_mixed = bst_reg.predict(X_test, pred_leaf=True)
    _assert_exact_parity(got_mixed, _reference_row_by_row(bst_reg, X_test))
    assert np.all(got_mixed[:, 0] == 0)


def test_pred_leaf_batch_arrow_table():
    pa = pytest.importorskip("pyarrow")
    rng = np.random.default_rng(505)
    n_train, ncol = 300, 12
    X_train = rng.standard_normal((n_train, ncol))
    y = X_train[:, 0] - X_train[:, 2] + 0.1 * rng.standard_normal(n_train)
    booster = flc.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "min_data_in_leaf": 5,
            "verbose": -1,
            "num_threads": 4,
            "seed": 31,
        },
        flc.Dataset(X_train, label=y, params={"verbose": -1}),
        num_boost_round=20,
    )
    X_test = rng.standard_normal((130, ncol))
    X_test[5, 0] = np.nan
    X_test[17, 3] = np.nan
    table = pa.table({f"f{i}": pa.array(X_test[:, i]) for i in range(ncol)})
    got_arrow = booster.predict(table, pred_leaf=True)
    expected = _reference_row_by_row(booster, X_test)
    _assert_exact_parity(got_arrow, expected)


def _walk_dumped_tree(node: dict, row: np.ndarray) -> int:
    """Independent Python tree walker against dump_model() JSON (bypassing FlatForest)."""
    while "leaf_index" not in node:
        fval = float(row[node["split_feature"]])
        if abs(fval) <= 1e-35 and not np.isnan(fval):
            fval = 0.0
        missing_type = node["missing_type"]
        if np.isnan(fval) and missing_type != "NaN":
            fval = 0.0
        is_missing = (missing_type == "NaN" and np.isnan(fval)) or (
            missing_type == "Zero" and fval == 0.0
        )
        if is_missing:
            go_left = bool(node["default_left"])
        else:
            go_left = fval <= float(node["threshold"])
        node = node["left_child"] if go_left else node["right_child"]
    return int(node["leaf_index"])


def test_pred_leaf_batch_matches_independent_dumped_tree_walk():
    rng = np.random.default_rng(606)
    n_train, ncol = 300, 10
    X_train = rng.standard_normal((n_train, ncol))
    y = X_train[:, 0] - 0.3 * X_train[:, 1] + 0.1 * rng.standard_normal(n_train)
    booster = flc.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "min_data_in_leaf": 5,
            "verbose": -1,
            "num_threads": 4,
            "seed": 41,
        },
        flc.Dataset(X_train, label=y, params={"verbose": -1}),
        num_boost_round=12,
    )
    X_test = _inject_edge_values(rng.standard_normal((70, ncol)))
    got = booster.predict(X_test, pred_leaf=True)
    dumped = booster.dump_model()["tree_info"]
    expected = np.array(
        [
            [_walk_dumped_tree(t["tree_structure"], X_test[r]) for t in dumped]
            for r in range(70)
        ],
        dtype=np.int32,
    )
    _assert_exact_parity(got, expected)
