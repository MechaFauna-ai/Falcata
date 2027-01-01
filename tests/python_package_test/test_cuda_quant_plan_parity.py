# coding: utf-8
"""Quantized trees must not depend on the split finder that a CUDA plan uses.

Which rows a candidate split has on each side is estimated from the Hessians, and the estimate is compared with
min_data_in_leaf. The finders have to round exact halves alike, or the same unweighted data gives other trees under
another plan. On weighted data the regular finder's estimate must not change when all sample weights are scaled.
"""

import numpy as np
import pytest

import falcata as flc

from .utils import BuildInfo

pytestmark = pytest.mark.skipif(not BuildInfo.has_cuda, reason="needs a CUDA build")


def _assert_same_200_trees(hybrid, classic):
    """Compare two model strings tree by tree, and name the first differing trees and their first differing fields."""
    hybrid, classic = (m.split("\nparameters:")[0].split("\nTree=")[1:] for m in (hybrid, classic))
    assert len(hybrid) == len(classic) == 200
    different = [i for i, (a, b) in enumerate(zip(hybrid, classic, strict=True)) if a != b]
    first = {
        i: next(
            (a.split("=")[0] for a, b in zip(hybrid[i].split("\n"), classic[i].split("\n"), strict=False) if a != b),
            "length",
        )
        for i in different[:5]
    }
    assert not different, f"{len(different)} of 200 trees differ, first tree and field: {first}"


@pytest.mark.parametrize(
    "quant", [{"use_quantized_grad": True}, {"quant_mode": "fixedpoint"}], ids=["stochastic", "fixedpoint"]
)
def test_multiclass_trees_do_not_depend_on_the_plan(quant):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((20000, 12)).astype(np.float32)
    y = np.argmax(X[:, :5] + rng.gumbel(size=(len(X), 5)), axis=1)

    def model_of(plan):
        params = {
            "objective": "multiclass",
            "num_class": 5,
            "num_leaves": 255,
            "max_depth": 10,
            "min_data_in_leaf": 20,
            "device_type": "cuda",
            "cuda_plan": plan,
            "seed": 0,
            "num_threads": 2,
            "verbosity": -1,
            **quant,
        }
        return flc.train(params, flc.Dataset(X, y, params=params), 40).model_to_string()

    _assert_same_200_trees(model_of("auto"), model_of("auto,hybrid:off"))


@pytest.mark.parametrize("weight_scale", [1, 5])
@pytest.mark.parametrize(
    ("plan", "regularization"),
    [
        ("auto", {"path_smooth": 1e-3}),
        ("auto,hybrid:off", {"path_smooth": 1e-3}),
        ("auto", {"lambda_l1": 1.0}),
        ("auto,hybrid:off", {"lambda_l1": 1.0}),
        ("auto,hybrid:off", {}),
    ],
    ids=["smoothing-auto", "smoothing-classic", "l1-auto", "l1-classic", "plain-classic"],
)
def test_exact_half_counts_ignore_the_weight_scale(plan, regularization, weight_scale):
    x, y, weight, params = _one_split_data(weight_scale)
    params.update(cuda_plan=plan, **regularization)
    data = flc.Dataset(x, y, weight=weight, params=params)
    assert flc.train(params, data, 1).dump_model()["tree_info"][0]["num_leaves"] == 2


@pytest.mark.parametrize("weight_scale", [1, 5])
def test_weights_set_after_the_booster_was_created_count_as_weights(weight_scale):
    x, y, weight, params = _one_split_data(weight_scale)
    params["cuda_plan"] = "auto,hybrid:off"
    data = flc.Dataset(x, y, params=params)
    booster = flc.Booster(params, data)
    data.set_weight(weight)
    booster.update()
    assert booster.dump_model()["tree_info"][0]["num_leaves"] == 2


@pytest.mark.parametrize("weight_scale", [1, 5])
def test_an_unweighted_feature_view_counts_by_the_training_weights(weight_scale):
    x, y, weight, params = _one_split_data(weight_scale)
    params["cuda_plan"] = "auto,hybrid:off"
    data = flc.Dataset(x, y, weight=weight, params=params)
    booster = flc.Booster(params, data)
    view = flc.Dataset(x, None, reference=data, params=params)
    booster.set_feature_views([view, data])
    booster.update()
    assert booster.dump_model()["tree_info"][0]["num_leaves"] == 2


def test_weights_cleared_after_a_weighted_tree_no_longer_count_as_weights():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((20000, 12)).astype(np.float32)
    y = np.argmax(x[:, :5] + rng.gumbel(size=(len(x), 5)), axis=1)

    def model_of(plan):
        params = {
            "objective": "multiclass",
            "num_class": 5,
            "num_leaves": 255,
            "max_depth": 10,
            "device_type": "cuda",
            "cuda_plan": plan,
            "use_quantized_grad": True,
            "seed": 0,
            "num_threads": 2,
            "verbosity": -1,
        }
        data = flc.Dataset(x, y, weight=np.full(len(x), 2.0), params=params)
        booster = flc.Booster(params, data)
        booster.update()
        data.set_weight(None)
        for _ in range(39):
            booster.update()
        return booster.model_to_string()

    # Once the weights are gone the plans must agree again, which needs the regular finder to leave integer quanta.
    _assert_same_200_trees(model_of("auto"), model_of("auto,hybrid:off"))


def test_weights_set_between_updates_reach_concurrently_trained_classes():
    x = np.repeat([0.0, 1.0], [32, 20]).reshape(-1, 1)
    y = np.concatenate([np.repeat([1, 2], 16), np.zeros(20)])
    weight = np.repeat([1.0, 2.0, 1.0, 2.0], [19, 13, 13, 7]) * 15
    params = {
        "objective": "multiclass",
        "num_class": 3,
        "boost_from_average": False,
        "use_quantized_grad": True,
        "quant_mode": "fixedpoint",
        "stochastic_rounding": False,
        "num_grad_quant_bins": 4,
        "num_leaves": 3,
        "max_depth": -1,
        "min_data_in_leaf": 20,
        "min_data_in_bin": 1,
        "feature_pre_filter": False,
        "device_type": "cuda",
        "cuda_plan": "auto,multiclass_concurrent:on,device_tree:off,warp_find:off",
        "seed": 0,
        "num_threads": 1,
        "verbosity": -1,
    }
    data = flc.Dataset(x, y, params=params)
    booster = flc.Booster(params, data)
    booster.update()
    booster.rollback_one_iter()
    data.set_weight(weight)
    booster.update()
    # class 0 has 54 of its 144 hessian units in the 20 rows on the right: 19.5 rows, which counts as 20
    assert booster.dump_model()["tree_info"][0]["num_leaves"] == 2


def _one_split_data(weight_scale):
    """52 rows whose only split has exactly 19.5 estimated rows on the right, with min_data_in_leaf = 20."""
    x = np.repeat([0.0, 1.0], [32, 20])
    weight = np.repeat([1.0, 2.0, 1.0, 2.0], [19, 13, 13, 7]) * weight_scale
    params = {
        "objective": "regression",
        "use_quantized_grad": True,
        "quant_mode": "fixedpoint",
        "stochastic_rounding": False,
        "num_grad_quant_bins": 4,
        "num_leaves": 3,
        "max_depth": 2,
        # the right side holds 54 of 144 hessian units in 52 rows: an estimated 19.5 rows, which counts as 20
        "min_data_in_leaf": 20,
        "min_data_in_bin": 1,
        "feature_pre_filter": False,
        "device_type": "cuda",
        "seed": 0,
        "num_threads": 1,
        "verbosity": -1,
    }
    return x.reshape(-1, 1), 10.0 * x, weight, params
