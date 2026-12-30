# coding: utf-8
"""CPU and CUDA must choose the same split among candidates whose gains differ only in the last bits (#1557).

The gradients and Hessians are multiples of 1/8, so the histograms are exact on both devices and only the order in which
the split scans add them up (and the kEpsilon they start from) decides between mirrored candidates.
"""

import numpy as np
import pytest

import falcata as flc

from .utils import BuildInfo

pytestmark = pytest.mark.skipif(not BuildInfo.has_cuda, reason="needs a CUDA build")


def _splits(node, path="r"):
    if "split_index" not in node:
        return []
    own = [(path, node["split_feature"], node["threshold"], node["internal_count"])]
    return own + _splits(node["left_child"], path + "l") + _splits(node["right_child"], path + "r")


@pytest.mark.parametrize("max_bin", [63, 255, 1023])
@pytest.mark.parametrize("nan_fraction", [0.0, 0.1])
@pytest.mark.parametrize("kind", ["scalar", "wide", "vector_leaf"])
def test_first_tree_matches_cpu_on_ties(kind, nan_fraction, max_bin):
    if kind != "scalar" and max_bin > 255:
        pytest.skip("this tree learner needs features with at most 256 bins")
    num_class = 3 if kind == "vector_leaf" else 1
    num_pairs = 600 if kind == "wide" else 4
    different = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        half = rng.normal(size=(200, num_pairs)).round(1)
        X = np.hstack([half, -half])
        X[rng.random(X.shape) < nan_fraction] = np.nan
        grad = rng.integers(-16, 17, size=(len(X), num_class)) / 8.0
        hess = np.repeat(rng.integers(1, 9, size=(len(X), 1)) / 8.0, num_class, axis=1)

        def objective(preds, train_data, grad=grad, hess=hess):
            return (grad, hess) if num_class > 1 else (grad[:, 0], hess[:, 0])

        trees = []
        for device in ("cpu", "cuda"):
            params = {
                "objective": objective,
                "num_class": num_class,
                "num_leaves": 15,
                "min_data_in_leaf": 3,
                "min_data_in_bin": 1,
                "min_sum_hessian_in_leaf": 0.0,
                "max_bin": max_bin,
                "quant_mode": "none",
                "num_threads": 2,
                "verbosity": -1,
                "device_type": device,
            }
            if kind == "vector_leaf":
                params["tree_mode"] = "vector_leaf"
            model = flc.train(params, flc.Dataset(X, np.zeros(len(X)), params={"max_bin": max_bin}), 1).dump_model()
            trees.append([sorted(_splits(t["tree_structure"])) for t in model["tree_info"]])
        assert trees[0][0], "the tree has no split"
        if trees[0] != trees[1]:
            different.append((seed, [d for d in zip(trees[0][0], trees[1][0], strict=False) if d[0] != d[1]][:1]))
    assert not different, f"{len(different)} of 20 models differ: {different[:3]}"
