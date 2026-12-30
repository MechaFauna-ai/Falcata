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


@pytest.mark.parametrize(
    "quant", [{"use_quantized_grad": True}, {"quant_mode": "fixedpoint"}], ids=["stochastic", "fixedpoint"]
)
def test_multiclass_trees_do_not_depend_on_the_plan(quant):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((20000, 12)).astype(np.float32)
    y = np.argmax(X[:, :5] + rng.gumbel(size=(len(X), 5)), axis=1)
    trees = []
    for plan in ("auto", "auto,hybrid:off"):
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
        model = flc.train(params, flc.Dataset(X, y, params=params), 40).model_to_string()
        trees.append(model.split("\nparameters:")[0].split("\nTree=")[1:])
    assert len(trees[0]) == len(trees[1]) == 200
    different = [i for i, (a, b) in enumerate(zip(*trees, strict=True)) if a != b]
    assert not different, f"{len(different)} of 200 trees differ, first {different[:5]}"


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
        "cuda_plan": plan,
        "seed": 0,
        "num_threads": 1,
        "verbosity": -1,
        **regularization,
    }
    data = flc.Dataset(x.reshape(-1, 1), 10.0 * x, weight=weight, params=params)
    assert flc.train(params, data, 1).dump_model()["tree_info"][0]["num_leaves"] == 2
