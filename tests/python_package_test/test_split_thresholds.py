# coding: utf-8
"""Parity and edge-case tests for Booster.get_split_value_histogram() C++ scan path."""

import numpy as np
import pytest

import falcata as lgb
from falcata import basic

try:
    import pandas as pd
except ImportError:
    pd = None


def _reference_split_value_histogram(booster: lgb.Booster, feature, bins=None, xgboost_style=False):
    """Exact pre-PR reference implementation using dump_model() + recursive Python walk."""

    def add(root):
        if "split_index" in root:
            if feature_names is not None and isinstance(feature, str):
                split_feature = feature_names[root["split_feature"]]
            else:
                split_feature = root["split_feature"]
            if split_feature == feature:
                if isinstance(root["threshold"], str):
                    raise lgb.basic.FalcataError("Cannot compute split value histogram for the categorical feature")
                values.append(root["threshold"])
            add(root["left_child"])
            add(root["right_child"])

    model = booster.dump_model()
    feature_names = model.get("feature_names")
    tree_infos = model["tree_info"]
    values = []
    for tree_info in tree_infos:
        add(tree_info["tree_structure"])

    if bins is None or isinstance(bins, int) and xgboost_style:
        n_unique = len(np.unique(values))
        bins = max(min(n_unique, bins) if bins is not None else n_unique, 1)
    hist, bin_edges = np.histogram(values, bins=bins)
    if xgboost_style:
        ret = np.column_stack((bin_edges[1:], hist))
        ret = ret[ret[:, 1] > 0]
        if lgb.compat.PANDAS_INSTALLED:
            return lgb.compat.pd_DataFrame(ret, columns=["SplitValue", "Count"])
        return ret
    return hist, bin_edges


def _assert_matches_reference(booster: lgb.Booster, feature, bins=None, xgboost_style=False):
    actual = booster.get_split_value_histogram(feature=feature, bins=bins, xgboost_style=xgboost_style)
    expected = _reference_split_value_histogram(booster, feature=feature, bins=bins, xgboost_style=xgboost_style)
    if xgboost_style:
        if pd is not None and lgb.compat.PANDAS_INSTALLED:
            pd.testing.assert_frame_equal(actual, expected)
        else:
            np.testing.assert_array_equal(actual, expected)
    else:
        hist_a, edges_a = actual
        hist_e, edges_e = expected
        np.testing.assert_array_equal(hist_a, hist_e)
        np.testing.assert_allclose(edges_a, edges_e, rtol=0, atol=0)


def _train_mixed_model():
    rng = np.random.default_rng(42)
    n = 400
    X = rng.normal(size=(n, 6))
    X[:, 2] = rng.integers(0, 8, size=n)  # categorical
    X[:, 5] = 0.0  # constant unused feature (0 splits)
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + (X[:, 2] >= 4) * 1.2 + 0.5 * X[:, 3] + rng.normal(scale=0.1, size=n)
    names = ["num_a", "num_b", "cat_c", "num_d", "num_e", "unused_f"]
    dtrain = lgb.Dataset(X, label=y, feature_name=names, categorical_feature=["cat_c"])
    bst = lgb.train(
        {"objective": "regression", "num_leaves": 15, "verbose": -1, "seed": 7},
        dtrain,
        num_boost_round=25,
    )
    return bst, names


@pytest.mark.parametrize("xgboost_style", [False, True])
@pytest.mark.parametrize("bins", [None, 1, 5, 50, "auto", [-2.0, -0.5, 0.5, 2.0]])
def test_split_histogram_parity_by_int_and_str(xgboost_style, bins):
    bst, names = _train_mixed_model()
    for idx, name in enumerate(names):
        if name == "cat_c":
            continue
        _assert_matches_reference(bst, idx, bins=bins, xgboost_style=xgboost_style)
        _assert_matches_reference(bst, np.int64(idx), bins=bins, xgboost_style=xgboost_style)
        _assert_matches_reference(bst, name, bins=bins, xgboost_style=xgboost_style)


def test_split_histogram_unused_unknown_and_out_of_range_features():
    bst, _ = _train_mixed_model()
    for feature in [5, "unused_f", "nonexistent_feature", -1, 999, 1 << 40, 0.0, 0.5, np.bool_(True), None]:
        for xgboost_style in (False, True):
            _assert_matches_reference(bst, feature, bins=None, xgboost_style=xgboost_style)
            _assert_matches_reference(bst, feature, bins=5, xgboost_style=xgboost_style)


def test_split_histogram_categorical_error():
    bst, _ = _train_mixed_model()
    for feature in (2, "cat_c"):
        for xgboost_style in (False, True):
            with pytest.raises(
                lgb.basic.FalcataError,
                match="Cannot compute split value histogram for the categorical feature",
            ):
                bst.get_split_value_histogram(feature, xgboost_style=xgboost_style)


def test_split_histogram_constant_trees():
    rng = np.random.default_rng(123)
    X = rng.normal(size=(50, 4))
    y = rng.normal(size=50)
    dtrain = lgb.Dataset(X, label=y)
    bst = lgb.train(
        {"objective": "regression", "min_data_in_leaf": 100, "verbose": -1, "seed": 1},
        dtrain,
        num_boost_round=5,
    )
    assert bst.num_trees() >= 1
    assert all(tree["num_leaves"] == 1 for tree in bst.dump_model()["tree_info"])
    for xgboost_style in (False, True):
        _assert_matches_reference(bst, 0, bins=None, xgboost_style=xgboost_style)
        _assert_matches_reference(bst, "Column_0", bins=5, xgboost_style=xgboost_style)


def test_split_histogram_empty_booster():
    X = np.ones((20, 3))
    y = np.zeros(20)
    bst = lgb.Booster(train_set=lgb.Dataset(X, label=y), params={"verbose": -1})
    assert bst.num_trees() == 0
    for xgboost_style in (False, True):
        _assert_matches_reference(bst, 0, bins=None, xgboost_style=xgboost_style)
        _assert_matches_reference(bst, "Column_0", bins=5, xgboost_style=xgboost_style)


def test_split_histogram_respects_best_iteration_and_multiclass():
    rng = np.random.default_rng(99)
    X = rng.normal(size=(400, 5))
    logits = np.column_stack([X[:, 0], X[:, 1], -X[:, 0] + X[:, 2]])
    y = np.argmax(logits, axis=1)
    dtrain = lgb.Dataset(X[:300], label=y[:300])
    dval = lgb.Dataset(X[300:], label=y[300:], reference=dtrain)
    bst = lgb.train(
        {
            "objective": "multiclass",
            "num_class": 3,
            "num_leaves": 15,
            "verbose": -1,
            "seed": 13,
        },
        dtrain,
        num_boost_round=30,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(3, verbose=False)],
    )
    bst.best_iteration = min(max(bst.best_iteration, 1), 10)
    for feat in (0, 1, 2, "Column_0"):
        for xgboost_style in (False, True):
            _assert_matches_reference(bst, feat, bins=None, xgboost_style=xgboost_style)
            _assert_matches_reference(bst, feat, bins="auto", xgboost_style=xgboost_style)


def test_split_histogram_categorical_after_best_iteration_does_not_raise():
    model_str = (
        "tree\n"
        "version=v4\n"
        "num_class=1\n"
        "num_tree_per_iteration=1\n"
        "label_index=0\n"
        "max_feature_idx=1\n"
        "objective=regression\n"
        "feature_names=f0 f1\n"
        "feature_infos=[0:10] 0:1:2\n"
        "\n"
        "Tree=0\n"
        "num_leaves=2\n"
        "num_cat=0\n"
        "split_feature=0\n"
        "split_gain=1.0\n"
        "threshold=3.5\n"
        "decision_type=2\n"
        "left_child=-1\n"
        "right_child=-2\n"
        "leaf_value=0.1 0.2\n"
        "leaf_weight=5 5\n"
        "leaf_count=5 5\n"
        "internal_value=0.0\n"
        "internal_weight=10\n"
        "internal_count=10\n"
        "shrinkage=1\n"
        "\n"
        "Tree=1\n"
        "num_leaves=2\n"
        "num_cat=1\n"
        "split_feature=1\n"
        "split_gain=2.0\n"
        "threshold=0\n"
        "decision_type=5\n"
        "left_child=-1\n"
        "right_child=-2\n"
        "leaf_value=-0.1 0.1\n"
        "leaf_weight=4 6\n"
        "leaf_count=4 6\n"
        "internal_value=0.0\n"
        "internal_weight=10\n"
        "internal_count=10\n"
        "cat_boundaries=0 1\n"
        "cat_threshold=3\n"
        "shrinkage=1\n"
        "\n"
        "end of trees\n"
    )
    bst = lgb.Booster(model_str=model_str)
    bst.best_iteration = 1
    _assert_matches_reference(bst, 1, xgboost_style=False)
    _assert_matches_reference(bst, "f1", xgboost_style=True)

    bst.best_iteration = 0
    with pytest.raises(
        lgb.basic.FalcataError,
        match="Cannot compute split value histogram for the categorical feature",
    ):
        bst.get_split_value_histogram(1)


def test_split_thresholds_frees_buffer_if_copy_fails(monkeypatch):
    bst, _ = _train_mixed_model()
    real_free = basic._LIB.FLC_FreeOwnedDoubleBuffer
    freed = []

    def free_and_record(pointer):
        freed.append(pointer)
        real_free(pointer)

    monkeypatch.setattr(basic._LIB, "FLC_FreeOwnedDoubleBuffer", free_and_record)
    monkeypatch.setattr(
        basic.ctypes,
        "memmove",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("copy failed")),
    )
    with pytest.raises(RuntimeError, match="copy failed"):
        bst.get_split_value_histogram(0)
    assert len(freed) == 1


@pytest.mark.parametrize(
    "extra_params",
    [
        {"boosting_type": "dart", "drop_rate": 0.2},
        {"boosting_type": "rf", "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.8},
        {"linear_tree": True},
    ],
)
def test_split_histogram_dart_rf_and_linear_tree(extra_params):
    rng = np.random.default_rng(77)
    X = rng.normal(size=(300, 4))
    y = 1.5 * X[:, 0] - X[:, 1] + 0.3 * X[:, 2] + rng.normal(scale=0.1, size=300)
    params = {"objective": "regression", "num_leaves": 15, "verbose": -1, "seed": 5, **extra_params}
    bst = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=10)
    for feat in (0, "Column_1"):
        for xgboost_style in (False, True):
            _assert_matches_reference(bst, feat, bins=None, xgboost_style=xgboost_style)
            _assert_matches_reference(bst, feat, bins="auto", xgboost_style=xgboost_style)
