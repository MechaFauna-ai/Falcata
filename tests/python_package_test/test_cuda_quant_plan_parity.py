# coding: utf-8
"""Quantized trees must not depend on the split finder that a CUDA plan uses.

Which rows a candidate split has on each side is estimated from the Hessians, and the estimate is compared with
min_data_in_leaf. The finders have to round exact halves alike, or the same unweighted data gives other trees under
another plan. On weighted data the estimate must also not change when all sample weights are scaled.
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
        ("auto", {}),
        ("auto,hybrid:off", {}),
    ],
    ids=["smoothing-auto", "smoothing-classic", "l1-auto", "l1-classic", "plain-auto", "plain-classic"],
)
def test_exact_half_counts_ignore_the_weight_scale(plan, regularization, weight_scale):
    x, y, weight, params = _one_split_data(weight_scale)
    params.update(cuda_plan=plan, **regularization)
    data = flc.Dataset(x, y, weight=weight, params=params)
    assert flc.train(params, data, 1).dump_model()["tree_info"][0]["num_leaves"] == 2


def test_weighted_half_counts_allow_the_same_splits_under_every_plan_and_weight_scale():
    """200 stumps whose one split has exactly k + 1/2 estimated rows on a side, with min_data_in_leaf = k + 1."""
    allowed = {(plan, scale): [] for plan in ("auto", "auto,hybrid:off") for scale in (1.0, 0.07, 5.0)}
    for k, x, weight in _half_count_cases(200):
        params = {
            "objective": "regression",
            "use_quantized_grad": True,
            "quant_mode": "fixedpoint",
            "stochastic_rounding": False,
            "num_grad_quant_bins": 6,
            "num_leaves": 3,
            "max_depth": 2,
            "min_data_in_leaf": k + 1,
            "min_sum_hessian_in_leaf": 0.0,
            "min_data_in_bin": 1,
            "feature_pre_filter": False,
            "device_type": "cuda",
            "seed": 0,
            "num_threads": 1,
            "verbosity": -1,
        }
        for (plan, scale), splits in allowed.items():
            params["cuda_plan"] = plan
            data = flc.Dataset(x, 10.0 * x[:, 0], weight=weight * scale, params=params)
            tree = flc.train(params, data, 1).dump_model()["tree_info"][0]
            splits.append(tree["num_leaves"] == 2)
    reference = allowed["auto,hybrid:off", 1.0]
    different = {key: sum(a != b for a, b in zip(got, reference, strict=True)) for key, got in allowed.items()}
    assert different == dict.fromkeys(allowed, 0)
    # the three others have an estimate that the division leaves just below the half
    assert sum(reference) == 197


@pytest.mark.parametrize("bins_per_side", [1, 8], ids=["narrow", "wide"])
@pytest.mark.parametrize("j", [4001, 20001, 100001])
def test_an_exact_half_on_a_large_leaf_passes_every_screen(j, bins_per_side):
    """1,000,000 rows whose best split has exactly k + 1/2 = 2.5 * j estimated rows on the right.

    The warp finder screens candidates in single precision before it counts them; the classic finder does not.
    """
    # The case has to be an exact half, so no dithering: quant_ef adds a phase to each row's Hessian units, which
    # rounds a few whole numbers of units up by one and so moves the total of this many rows off its exact value.
    for plan in ("auto,quant_ef:off", "auto,hybrid:off,quant_ef:off"):
        assert _large_leaf_splits_at_the_half(j, bins_per_side, plan) == [True, False], plan


@pytest.mark.parametrize("bins_per_side", [1, 8], ids=["narrow", "wide"])
@pytest.mark.parametrize("j", [4001, 20001, 100001])
def test_a_large_leaf_is_decided_alike_by_both_finders(j, bins_per_side):
    """The same rows with the default dithering, which may put the estimate on either side of the half."""
    warp = _large_leaf_splits_at_the_half(j, bins_per_side, "auto")
    assert warp == _large_leaf_splits_at_the_half(j, bins_per_side, "auto,hybrid:off")


def _large_leaf_splits_at_the_half(j, bins_per_side, plan):
    """Whether the split with 2.5 * j estimated rows on the right is taken with min_data_in_leaf = k + 1 and k + 2."""
    m = 200000
    right = 3 * j
    weight = np.ones(5 * m)
    # the left side's 5 * m - right rows carry 6 * m - right weight: one row of 3, m - 2 rows of 2, the rest 1
    weight[0] = 3.0
    weight[1 : m - 1] = 2.0
    side = np.repeat([0, 1], [5 * m - right, right])
    x = (side * bins_per_side + np.arange(5 * m) % bins_per_side).astype(np.float32).reshape(-1, 1)
    k = (5 * j - 1) // 2
    params = {
        "objective": "regression",
        "use_quantized_grad": True,
        "quant_mode": "fixedpoint",
        "stochastic_rounding": False,
        "num_grad_quant_bins": 6,
        "num_leaves": 2,
        "min_data_in_bin": 1,
        "feature_pre_filter": False,
        "device_type": "cuda",
        "cuda_plan": plan,
        "seed": 0,
        "num_threads": 2,
        "verbosity": -1,
    }
    data = flc.Dataset(x, 10.0 * side, weight=weight * 0.07, params=params, free_raw_data=False).construct()
    at_the_half = []
    for min_data in (k + 1, k + 2):
        booster = flc.train({**params, "min_data_in_leaf": min_data}, data, 1)
        root = booster.dump_model()["tree_info"][0]["tree_structure"]
        at_the_half.append(int(root.get("threshold", -1.0)) == bins_per_side - 1)
    return at_the_half


def test_fp32_finders_round_an_exact_half_alike_on_a_large_total():
    """The right side holds 897 of 34,500,046 quanta of 750,001 rows, which is exactly 19.5 estimated rows.

    The total has no fp32 representation, so the finders have to divide by it in fp64 before they round to fp32.
    """
    n = 750001
    weight = np.full(n, 46.0)
    weight[:2] = 64.0, 51.0
    weight[-1] = 23.0
    x = np.zeros((n, 1), dtype=np.float32)
    x[-20:] = 1.0
    params = {
        "objective": "regression",
        "use_quantized_grad": True,
        "quant_mode": "fixedpoint",
        "stochastic_rounding": False,
        "num_grad_quant_bins": 64,
        "num_leaves": 3,
        "max_depth": 2,
        "min_data_in_leaf": 20,
        "min_data_in_bin": 1,
        "bin_construct_sample_cnt": n,
        "feature_pre_filter": False,
        "device_type": "cuda",
        "cuda_precision": "fp32",
        "seed": 0,
        "num_threads": 2,
        "verbosity": -1,
    }
    data = flc.Dataset(x, 10.0 * x[:, 0], weight=weight * 3 / 64, params=params, free_raw_data=False).construct()
    for plan in ("auto,quant_ef:off", "auto,quant_ef:off,hybrid:off"):
        booster = flc.train({**params, "cuda_plan": plan}, data, 1)
        assert booster.dump_model()["tree_info"][0]["num_leaves"] == 2, plan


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


def _half_count_cases(cases):
    """(k, x, weight): integer weights 1 to 3 on two feature values, the right one holding k + 1/2 estimated rows."""
    rng = np.random.default_rng(0)
    done = 0
    while done < cases:
        rows = int(rng.integers(60, 400))
        total = int(rng.integers(rows, 3 * rows))
        k = int(rng.integers(5, rows // 2 - 2))
        if (2 * k + 1) * total % (2 * rows):
            continue
        right_units = (2 * k + 1) * total // (2 * rows)
        left_units = total - right_units
        low = max(-(-right_units // 3), rows - left_units)
        high = min(right_units, rows - -(-left_units // 3))
        if low > high:
            continue
        right_rows = int(rng.integers(low, high + 1))
        sides = []
        for side_rows, units in ((rows - right_rows, left_units), (right_rows, right_units)):
            weight = np.ones(side_rows)
            extra = rng.permutation(np.repeat(np.arange(side_rows), 2))[: units - side_rows]
            np.add.at(weight, extra, 1.0)
            sides.append(weight)
        # the largest weight sets the quantum, so that a weight of w is 2 * w units
        if max(sides[0].max(), sides[1].max()) != 3:
            continue
        done += 1
        yield k, np.repeat([0.0, 1.0], [rows - right_rows, right_rows]).reshape(-1, 1), np.concatenate(sides)
