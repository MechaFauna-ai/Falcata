# coding: utf-8
"""Parity and edge-case tests for Booster.trees_to_dataframe()."""

import gc
import re

import numpy as np
import pytest

import falcata as lgb

pd = pytest.importorskip("pandas")


def _assert_matches_json_reference(bst: lgb.Booster) -> pd.DataFrame:
    df_fast = bst.trees_to_dataframe()
    df_ref = bst._trees_to_dataframe_from_dump()
    pd.testing.assert_frame_equal(df_fast, df_ref)
    # Verify Arrow/NumPy backing buffers remain alive after GC.
    gc.collect()
    pd.testing.assert_frame_equal(df_fast, df_ref)
    return df_fast


def test_trees_to_dataframe_regression_int_and_float_weights():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(300, 8))
    y = 2.0 * X[:, 0] - X[:, 1] + 0.5 * X[:, 3] + rng.normal(scale=0.1, size=300)

    # Unit-weight regression: Hessians are exact integers -> int64 weight column.
    bst_int_w = lgb.train(
        {"objective": "regression", "num_leaves": 15, "verbose": -1, "seed": 7},
        lgb.Dataset(X, label=y),
        num_boost_round=12,
    )
    df_int_w = _assert_matches_json_reference(bst_int_w)
    assert df_int_w["weight"].dtype == np.int64
    assert df_int_w["count"].dtype == np.int64

    # Fractional sample weights -> float64 weight column.
    w = rng.uniform(0.25, 2.75, size=300)
    bst_flt_w = lgb.train(
        {"objective": "regression", "num_leaves": 15, "verbose": -1, "seed": 7},
        lgb.Dataset(X, label=y, weight=w),
        num_boost_round=12,
    )
    df_flt_w = _assert_matches_json_reference(bst_flt_w)
    assert df_flt_w["weight"].dtype == np.float64


@pytest.mark.parametrize("zero_as_missing", [False, True])
@pytest.mark.parametrize("use_missing", [True, False])
def test_trees_to_dataframe_binary_and_missing_types(zero_as_missing, use_missing):
    rng = np.random.default_rng(123)
    X = rng.normal(size=(400, 6))
    X[rng.random(X.shape) < 0.15] = np.nan
    X[rng.random(X.shape) < 0.15] = 0.0
    y = (X[:, 0] + np.nan_to_num(X[:, 1]) > 0).astype(int)
    params = {
        "objective": "binary",
        "num_leaves": 15,
        "zero_as_missing": zero_as_missing,
        "use_missing": use_missing,
        "verbose": -1,
        "seed": 11,
    }
    bst = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=10)
    _assert_matches_json_reference(bst)


def test_trees_to_dataframe_multiclass_and_best_iteration():
    rng = np.random.default_rng(99)
    X = rng.normal(size=(400, 6))
    logits = np.column_stack([X[:, 0], X[:, 1], -X[:, 0] + X[:, 2], -X[:, 1] - X[:, 2]])
    y = np.argmax(logits, axis=1)
    dtrain = lgb.Dataset(X[:300], label=y[:300])
    dval = lgb.Dataset(X[300:], label=y[300:], reference=dtrain)
    bst = lgb.train(
        {
            "objective": "multiclass",
            "num_class": 4,
            "num_leaves": 9,
            "learning_rate": 0.2,
            "verbose": -1,
            "seed": 5,
        },
        dtrain,
        num_boost_round=12,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(stopping_rounds=5, verbose=False)],
    )
    assert bst.current_iteration() >= 6
    _assert_matches_json_reference(bst)
    # Explicitly test best_iteration truncation parity as well.
    bst.best_iteration = 3
    df = _assert_matches_json_reference(bst)
    assert df["tree_index"].nunique() == 3 * 4


def test_trees_to_dataframe_categorical_mixed_and_cat_only():
    rng = np.random.default_rng(2026)
    n = 600
    cat0 = rng.integers(0, 12, size=n)
    cat1 = rng.integers(0, 45, size=n)  # > 32 categories to span multiple bitset words
    num0 = rng.normal(size=n)
    y = (cat0 % 3 == 0).astype(float) * 2.0 + (cat1 % 5 == 0).astype(float) - 0.5 * num0 + rng.normal(scale=0.1, size=n)

    # Mixed numeric + categorical splits (threshold column has object dtype).
    df_mix = pd.DataFrame({"num0": num0, "cat0": pd.Categorical(cat0), "cat1": pd.Categorical(cat1)})
    bst_mix = lgb.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "min_data_in_leaf": 5,
            "min_data_per_group": 5,
            "verbose": -1,
            "seed": 3,
        },
        lgb.Dataset(df_mix, label=y),
        num_boost_round=10,
    )
    out_mix = _assert_matches_json_reference(bst_mix)
    assert out_mix["threshold"].dtype == object
    assert (out_mix["decision_type"] == "==").any()
    assert (out_mix["decision_type"] == "<=").any()

    # Categorical-only splits (threshold column has string dtype in pandas 3 / object in pandas 2).
    df_cat = pd.DataFrame({"cat0": pd.Categorical(cat0), "cat1": pd.Categorical(cat1)})
    bst_cat = lgb.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "min_data_in_leaf": 5,
            "min_data_per_group": 5,
            "verbose": -1,
            "seed": 3,
        },
        lgb.Dataset(df_cat, label=y),
        num_boost_round=10,
    )
    out_cat = _assert_matches_json_reference(bst_cat)
    assert (out_cat["decision_type"] == "==").any()
    assert not (out_cat["decision_type"] == "<=").any()


@pytest.mark.parametrize("boost_from_average", [True, False])
@pytest.mark.parametrize("linear_tree", [False, True])
def test_trees_to_dataframe_single_leaf_only(boost_from_average, linear_tree):
    rng = np.random.default_rng(77)
    X = rng.normal(size=(50, 4))
    y = rng.normal(size=50)
    bst = lgb.train(
        {
            "objective": "regression",
            "linear_tree": linear_tree,
            "min_data_in_leaf": 100,
            "boost_from_average": boost_from_average,
            "feature_pre_filter": False,
            "device_type": "cpu",
            "verbose": -1,
        },
        lgb.Dataset(X, label=y),
        num_boost_round=4,
    )
    df = _assert_matches_json_reference(bst)
    assert len(df) == bst.num_trees()
    assert df.loc[0, "weight"] is None
    assert df.loc[0, "count"] is None


def test_trees_to_dataframe_mixed_single_leaf_and_multi_leaf():
    # Craft a model containing both a multi-leaf tree and a single-leaf tree.
    model = (
        "tree\n"
        "version=v4\n"
        "num_class=1\n"
        "num_tree_per_iteration=1\n"
        "label_index=0\n"
        "max_feature_idx=1\n"
        "objective=regression\n"
        "feature_names=feat_α feat_β\n"
        "feature_infos=[0:10] [0:10]\n"
        "\n"
        "Tree=0\n"
        "num_leaves=2\n"
        "num_cat=0\n"
        "split_feature=0\n"
        "split_gain=4.5\n"
        "threshold=3.25\n"
        "decision_type=2\n"
        "left_child=-1\n"
        "right_child=-2\n"
        "leaf_value=0.25 0.75\n"
        "leaf_weight=10 15\n"
        "leaf_count=10 15\n"
        "internal_value=0.5\n"
        "internal_weight=25\n"
        "internal_count=25\n"
        "shrinkage=1\n"
        "\n"
        "Tree=1\n"
        "num_leaves=1\n"
        "num_cat=0\n"
        "leaf_value=0.0\n"
        "leaf_count=25\n"
        "shrinkage=1\n"
        "\n"
        "end of trees\n"
    )
    bst = lgb.Booster(model_str=model)
    df = _assert_matches_json_reference(bst)
    assert df["weight"].dtype == np.float64
    assert df["count"].dtype == np.float64
    assert np.isnan(df.loc[3, "weight"])
    assert np.isnan(df.loc[3, "count"])
    assert df.loc[0, "split_feature"] == "feat_α"


def test_trees_to_dataframe_vector_leaf_fallback():
    rng = np.random.default_rng(19)
    X = rng.normal(size=(120, 4))
    y = 1.5 * X[:, 0] - 0.5 * X[:, 1]
    scalar = lgb.train(
        {"objective": "regression", "num_leaves": 7, "verbose": -1, "seed": 1},
        lgb.Dataset(X, label=y),
        num_boost_round=3,
    )
    # Widen leaves to 2-target vector leaves (mirrors test_vector_leaf.py).
    lines = []
    for line in scalar.model_to_string().splitlines():
        if line.startswith("num_class="):
            lines.append("num_class=2")
        elif line.startswith("objective="):
            lines.append("objective=multi_regression num_class:2")
        elif line.startswith("leaf_value="):
            vals = [float(v) for v in line.removeprefix("leaf_value=").split()]
            widened = [item for v in vals for item in (v, 2.0 * v)]
            lines.append("leaf_value_dim=2")
            lines.append("leaf_value=" + " ".join(map(repr, widened)))
        else:
            lines.append(line)
    model_str = "\n".join(lines) + "\n"
    tree_start = model_str.index("Tree=0\n")
    tree_end = model_str.index("end of trees\n", tree_start)
    payload = model_str[tree_start:tree_end]
    starts = [m.start() for m in re.finditer(r"(?m)^Tree=\d+\n", payload)]
    sizes = [b - a for a, b in zip(starts, starts[1:] + [len(payload)], strict=True)]
    model_str = re.sub(r"(?m)^tree_sizes=.*$", "tree_sizes=" + " ".join(map(str, sizes)), model_str, count=1)

    vec_bst = lgb.Booster(model_str=model_str)
    assert vec_bst._leaf_value_dim() == 2
    _assert_matches_json_reference(vec_bst)

    # Confirm vector-leaf trees_to_dataframe() uses native C ABI without calling dump_model().
    def _fail_dump(*args, **kwargs):
        raise AssertionError("vector-leaf trees_to_dataframe() must not fall back to dump_model()")

    orig_dump = vec_bst.dump_model
    vec_bst.dump_model = _fail_dump  # type: ignore[method-assign]
    try:
        df_native = vec_bst.trees_to_dataframe()
        assert len(df_native) > 0
        leaf_rows = df_native[df_native["left_child"].isna()]
        assert all(isinstance(v, list) and len(v) == 2 for v in leaf_rows["value"])
    finally:
        vec_bst.dump_model = orig_dump  # type: ignore[method-assign]


def test_trees_to_dataframe_python_string_storage_fallback():
    rng = np.random.default_rng(55)
    n = 300
    df_x = pd.DataFrame(
        {
            "num0": rng.normal(size=n),
            "cat0": pd.Categorical(rng.integers(0, 8, size=n)),
        }
    )
    y = df_x["num0"].to_numpy() + (df_x["cat0"].cat.codes.to_numpy() > 3).astype(float)
    bst = lgb.train(
        {"objective": "regression", "num_leaves": 15, "verbose": -1, "seed": 2},
        lgb.Dataset(df_x, label=y),
        num_boost_round=8,
    )
    # Exercise non-pyarrow string storage path as well.
    with pd.option_context("mode.string_storage", "python"):
        _assert_matches_json_reference(bst)


def test_trees_to_dataframe_empty_booster_raises():
    X = np.ones((20, 3))
    y = np.zeros(20)
    bst = lgb.Booster(train_set=lgb.Dataset(X, label=y), params={"verbose": -1})
    with pytest.raises(lgb.basic.FalcataError, match="no trees"):
        bst.trees_to_dataframe()
