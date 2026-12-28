"""Quantized training of multi-target vector leaves with categorical features and with quant_train_renew_leaf."""

import numpy as np
import pytest

from .test_vector_leaf_regularization import DEVICES, make_data, to_classes, train

CATEGORICAL = {"num_leaves": 9, "min_data_per_group": 10, "cat_l2": 3.0, "cat_smooth": 5.0}


def _quantized_case(objective, cats=(1, 3), num_cats=12):
    X, Y = make_data(11, n=3000, cat=cats, num_cats=num_cats)
    return X, to_classes(Y) if objective == "multiclass" else Y


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("num_cats", [3, 12], ids=["onehot", "sorted"])
@pytest.mark.parametrize("extra", [{}, {"max_depth": 4}, {"lambda_l1": 2.0}, {"cat_random_search": 30}], ids=str)
def test_quantized_categorical_is_as_good_as_full_precision(extra, num_cats, device):
    X, Y = _quantized_case("multi_regression", num_cats=num_cats)
    error = {}
    for mode in ("none", "fixedpoint"):
        params = {**CATEGORICAL, **extra, "quant_mode": mode, "num_leaves": 15}
        bst = train(device, X, Y, params, rounds=20, cat=(1, 3), keep_data=True)
        assert any(t["num_cat"] > 0 for t in bst.dump_model()["tree_info"])
        error[mode] = np.mean((bst.predict(X) - Y) ** 2)
        # the scores kept while training come from the same splits as the model's predictions
        np.testing.assert_allclose(bst._Booster__inner_predict(data_idx=0), bst.predict(X), rtol=1e-4, atol=1e-4)
    assert error["fixedpoint"] < 1.05 * error["none"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("num_cats", [3, 12], ids=["onehot", "sorted"])
@pytest.mark.parametrize("growth", [{"num_leaves": 15}, {"num_leaves": 16, "max_depth": 4}], ids=["leaves", "depth"])
def test_quantized_categorical_matches_scalar_trees(growth, num_cats, device):
    """Copies of one target are quantized alike, so every target must get the scalar model of the same device."""
    X, Y = _quantized_case("multi_regression", num_cats=num_cats)
    params = {**CATEGORICAL, **growth, "quant_mode": "fixedpoint"}
    vector = train(device, X, np.repeat(Y[:, :1], 2, axis=1), params, rounds=5, cat=(1, 3))
    scalar_params = {**params, "objective": "regression", "tree_mode": "scalar"}
    scalar = train(device, X, Y[:, 0], scalar_params, rounds=5, cat=(1, 3))
    np.testing.assert_allclose(
        vector.predict(X), np.repeat(scalar.predict(X)[:, None], 2, axis=1), rtol=1e-5, atol=1e-5
    )


def _gains(node):
    if "split_gain" not in node:
        return []
    return [node["split_gain"], *_gains(node["left_child"]), *_gains(node["right_child"])]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
@pytest.mark.parametrize("growth", [{"num_leaves": 15}, {"num_leaves": 16, "max_depth": 4}], ids=["leaves", "depth"])
def test_gains_below_a_sorted_split_do_not_contain_cat_l2(growth, quant_mode, device):
    """The parent's gain is subtracted with lambda_l2 alone, also where the parent comes from a sorted split."""
    X, Y = _quantized_case("multi_regression")
    params = {**CATEGORICAL, **growth, "quant_mode": quant_mode}
    vector = train(device, X, np.repeat(Y[:, :1], 2, axis=1), params, rounds=1, cat=(1, 3))
    scalar_params = {**params, "objective": "regression", "tree_mode": "scalar"}
    scalar = train(device, X, Y[:, 0], scalar_params, rounds=1, cat=(1, 3))
    vector_gains, scalar_gains = (_gains(m.dump_model()["tree_info"][0]["tree_structure"]) for m in (vector, scalar))
    assert vector.dump_model()["tree_info"][0]["num_cat"] > 1
    np.testing.assert_allclose(vector_gains, 2 * np.array(scalar_gains), rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cats", [(), (1, 3)], ids=["numerical", "categorical"])
@pytest.mark.parametrize("objective", ["multi_regression", "multiclass"])
def test_renewed_leaves_are_exact(objective, cats, device):
    """quant_train_renew_leaf: a leaf's outputs come from the full-precision gradients of its rows."""
    X, Y = _quantized_case(objective, cats)
    params = {**CATEGORICAL, "objective": objective, "use_quantized_grad": True, "quant_mode": "stochastic"}
    params.update(quant_train_renew_leaf=True, num_class=3, learning_rate=1.0, lambda_l2=1.0)
    bst = train(device, X, Y, params, rounds=1, cat=cats)
    if objective == "multiclass":
        labels = np.eye(3)[Y]
        grad, hess = 1 / 3 - labels, np.full(labels.shape, 3 / 2 * (1 / 3) * (2 / 3))
    else:
        grad, hess = -Y, np.ones(Y.shape)
    leaf = bst.predict(X, pred_leaf=True).reshape(-1)
    raw = bst.predict(X, raw_score=True)
    assert len(np.unique(leaf)) > 4
    for i in np.unique(leaf):
        rows = leaf == i
        expected = -grad[rows].sum(0) / (hess[rows].sum(0) + 1.0)
        np.testing.assert_allclose(raw[rows], np.repeat(expected[None], rows.sum(), axis=0), rtol=1e-5, atol=1e-5)
