# coding: utf-8
"""Quantized trees must not depend on the split finder that a CUDA plan uses.

Which rows a candidate split has on each side is estimated from the Hessians, and the estimate is compared with
min_data_in_leaf. The finders have to round exact halves alike, or the same data gives other trees under another plan,
and as the CPU does where CPU and CUDA share the rule (path smoothing).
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


def _half_row_cases(count, max_weight=3):
    """Data with one possible split whose right side has exactly k + 1/2 estimated rows, as (k, weights, sides)."""
    rng = np.random.default_rng(0)
    done = 0
    while done < count:
        n = int(rng.integers(60, 400))
        total = int(rng.integers(n, max_weight * n))
        k = int(rng.integers(5, n // 2 - 2))
        if (2 * k + 1) * total % (2 * n):
            continue
        right = (2 * k + 1) * total // (2 * n)  # in units of the quantized hessian
        low = max(-(-right // max_weight), n - (total - right))
        high = min(right, n + (-(total - right) // max_weight))
        if low > high:
            continue
        right_rows = int(rng.integers(low, high + 1))
        sides = []
        for rows, units in ((n - right_rows, total - right), (right_rows, right)):
            weight = np.ones(rows)
            slots = rng.permutation(np.repeat(np.arange(rows), max_weight - 1))[: units - rows]
            np.add.at(weight, slots, 1)
            sides.append(weight)
        if max(side.max() for side in sides) != max_weight:
            continue
        done += 1
        scale = rng.uniform(0.01, 0.2)
        yield k, np.concatenate(sides) * scale, np.repeat([0.0, 1.0], [len(side) for side in sides])


def test_exact_half_counts_with_path_smoothing_match_cpu():
    splits = {"cpu": [], "cuda": []}
    for k, weight, x in _half_row_cases(200):
        for device, decisions in splits.items():
            params = {
                "objective": "regression",
                "use_quantized_grad": True,
                "quant_mode": "fixedpoint",
                "stochastic_rounding": False,
                "num_grad_quant_bins": 6,
                "path_smooth": 1e-3,
                "num_leaves": 3,
                "max_depth": 2,
                "min_data_in_leaf": k + 1,
                "min_data_in_bin": 1,
                "feature_pre_filter": False,
                "device_type": device,
                "seed": 0,
                "num_threads": 1,
                "verbosity": -1,
            }
            data = flc.Dataset(x.reshape(-1, 1), 10.0 * x, weight=weight, params=params)
            decisions.append(flc.train(params, data, 1).dump_model()["tree_info"][0]["num_leaves"])
    np.testing.assert_array_equal(splits["cuda"], splits["cpu"])
