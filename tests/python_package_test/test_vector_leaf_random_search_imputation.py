"""cat_random_search and missing_value_policy on multi-target vector leaves.

The expected trees come from the brute-force learner of ``test_vector_leaf_regularization``.
"""

import numpy as np
import pytest

import falcata as flc

from .test_vector_leaf_regularization import DEVICES, check_against_reference, make_data, train

CATEGORICAL = {"num_leaves": 9, "min_data_per_group": 10, "cat_l2": 3.0, "cat_smooth": 5.0}
IMPUTATION = ["local_imputation", "random_local_imputation"]
EXTRA = {
    "plain": {},
    "l1": {"lambda_l1": 3.0, "path_smooth": 5.0},
    "extra": {"extra_trees": True},
    "monotone": {"monotone_constraints": [1, 0, -1, 0, 0]},
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("trials", [1, 7, 300])
@pytest.mark.parametrize("name", list(EXTRA))
def test_cat_random_search_matches_brute_force_reference(name, trials, device):
    params = {**CATEGORICAL, **EXTRA[name], "cat_random_search": trials}
    check_against_reference(device, 6, params, cat=(1, 3), num_cats=11)


@pytest.mark.parametrize("device", DEVICES)
def test_cat_random_search_level_growth(device):
    params = {**CATEGORICAL, "cat_random_search": 20, "max_depth": 4, "num_leaves": 16}
    check_against_reference(device, 7, params, cat=(1, 3), num_cats=11)


@pytest.mark.parametrize("device", DEVICES)
def test_cat_random_search_leaves_one_hot_features_alone(device):
    X, Y = make_data(8, cat=(1,), num_cats=3)
    plain, random = (train(device, X, Y, {**CATEGORICAL, "cat_random_search": n}, cat=(1,)) for n in (0, 5))
    np.testing.assert_allclose(random.predict(X), plain.predict(X), rtol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("growth", [{"num_leaves": 9}, {"num_leaves": 16, "max_depth": 4}], ids=["leaves", "depth"])
@pytest.mark.parametrize("policy", IMPUTATION)
@pytest.mark.parametrize("name", list(EXTRA))
def test_imputation_matches_brute_force_reference(name, policy, growth, device):
    check_against_reference(device, 9, {**EXTRA[name], **growth, "missing_value_policy": policy})


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("zero_as_missing", [False, True])
@pytest.mark.parametrize("policy", IMPUTATION)
def test_imputation_matches_scalar_trees(policy, zero_as_missing, device):
    """With copies of one target the split is the scalar learner's; the drawn bins are the same too."""
    X, Y = make_data(10, n=900)
    if zero_as_missing:
        X = np.where(np.isnan(X), 0.0, X - 3.0)
    params = {"missing_value_policy": policy, "zero_as_missing": zero_as_missing, "num_leaves": 8}
    vector = train(device, X, np.repeat(Y[:, :1], 3, axis=1), params)
    scalar = train(device, X, Y[:, 0], {**params, "objective": "regression", "tree_mode": "scalar"})
    np.testing.assert_allclose(
        vector.predict(X), np.repeat(scalar.predict(X)[:, None], 3, axis=1), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "option",
    [
        {"cat_random_search": 3},
        {"missing_value_policy": "local_imputation"},
        {"missing_value_policy": "random_local_imputation"},
        {"monotone_constraints": [1, 0, 0, 0, 0]},
        {"interaction_constraints": [[0, 1], [2, 3, 4]]},
    ],
    ids=str,
)
@pytest.mark.parametrize("start", [{}, {"boost_from_average": True}, {"boost_from_average": False}], ids=str)
def test_a_model_without_splits_predicts_the_averages(start, option, device):
    """As with scalar trees, when an option can be the reason that the first tree has no split."""
    X, Y = make_data(12, cat=(1,), num_cats=9)
    Y = Y + [5.0, -3.0, 40.0]
    # no split leaves this many rows on both sides
    bst = train(device, X, Y, {**option, **start, "min_data_in_leaf": len(X) // 2 + 1}, cat=(1,))
    assert bst.num_trees() == 1
    np.testing.assert_allclose(bst.predict(X), np.tile(Y.mean(0), (len(X), 1)), rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_a_mean_that_is_a_whole_bin_with_quantized_gradients(device):
    """The mean observed bin is the threshold's own bin, so missing values go left, whatever the rounding of the sums."""
    X = np.repeat([0.0, 0.0, 1.0, 2.0, np.nan], 100)[:, None]
    y = np.repeat([0.0, 0.0, 1.0, 9.0, 3.0], 100)
    weight = np.repeat([0.1, 0.2, 0.4, 0.3, 0.4], 100)
    params = {
        "num_leaves": 3,
        "min_data_in_leaf": 1,
        "quant_mode": "fixedpoint",
        "quant_bins": 4,
        "missing_value_policy": "local_imputation",
    }
    bst = train(device, X, np.stack([y, -y], axis=1), params, rounds=1, weight=weight)
    root = bst.dump_model()["tree_info"][0]["tree_structure"]
    assert root["threshold"] == pytest.approx(1.5)
    assert root["default_left"]


def test_the_options_stay_refused_where_they_are_not_supported():
    X, Y = make_data(12)
    for option in ({"cat_random_search": 3}, {"missing_value_policy": "local_imputation"}):
        with pytest.raises(flc.basic.FalcataError, match="does not support|not supported|requires"):
            train("metal", X, Y, option)
