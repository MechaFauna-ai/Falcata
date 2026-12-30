# coding: utf-8
"""CPU and CUDA must choose the same split among candidates whose gains differ only in the last bits (#1557)."""

import numpy as np
import pytest

import falcata as flc

from .utils import BuildInfo

pytestmark = pytest.mark.skipif(not BuildInfo.has_cuda, reason="needs a CUDA build")


def _splits(node, path="r"):
    if "split_index" not in node:
        return []
    own = [(path, node["split_feature"], node["threshold"], node["decision_type"], node["internal_count"])]
    return own + _splits(node["left_child"], path + "l") + _splits(node["right_child"], path + "r")


@pytest.mark.parametrize("max_bin", [63, 255, 1023])
@pytest.mark.parametrize("nan_fraction", [0.0, 0.1])
@pytest.mark.parametrize("kind", ["binary", "multiclass", "vector_leaf"])
def test_first_tree_matches_cpu_on_ties(kind, nan_fraction, max_bin):
    """Few rows and mirrored columns give many exactly tied gains; the scan order and the hessian seed decide them."""
    if kind == "vector_leaf" and max_bin > 255:
        pytest.skip("vector-leaf training needs features with at most 256 bins")
    for seed in range(6):
        rng = np.random.default_rng(seed)
        half = rng.normal(size=(150, 4)).round(1)
        X = np.hstack([half, -half])
        X[rng.random(X.shape) < nan_fraction] = np.nan
        score = np.nansum(X[:, :2], axis=1) + rng.normal(size=len(X)) * 0.5
        params = {
            "num_leaves": 15,
            "min_data_in_leaf": 3,
            "min_data_in_bin": 1,
            "max_bin": max_bin,
            "quant_mode": "none",
            "num_threads": 2,
            "verbosity": -1,
        }
        if kind == "binary":
            params["objective"] = "binary"
            y = (score > 0).astype(np.float64)
        else:
            params.update(objective="multiclass", num_class=3)
            y = np.digitize(score, [-0.5, 0.5]).astype(np.float64)
            if kind == "vector_leaf":
                params["tree_mode"] = "vector_leaf"
        trees = []
        for device in ("cpu", "cuda"):
            p = {**params, "device_type": device}
            if device == "cuda":
                p["cuda_plan"] = "auto,nonquant_deterministic:on"
            model = flc.train(p, flc.Dataset(X, y, params=p), 1).dump_model()
            trees.append([_splits(t["tree_structure"]) for t in model["tree_info"]])
        assert [sorted(t) for t in trees[0]] == [sorted(t) for t in trees[1]], f"seed={seed}"
