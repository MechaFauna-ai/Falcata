# coding: utf-8
"""Node statistics of trees grown split by split on CUDA (cuda_plan=auto,hybrid:off, monotone constraints, CEGB).

The tree kernel reads the chosen split's record on the tree's own stream, and the search of the new left child
writes the same record. The search has to wait for the read, or a node records its child's gain and weight: repeated
fits then write different model texts and a node weighs less than its children.
"""

import os

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)

NUM_FEATURES = 8
FITS = 20
CASES = {
    "fixedpoint": {"cuda_plan": "auto,hybrid:off", "quant_mode": "fixedpoint"},
    "fixedpoint-deterministic": {"cuda_plan": "auto,hybrid:off", "quant_mode": "fixedpoint", "deterministic": True},
    "stochastic": {"cuda_plan": "auto,hybrid:off", "quant_mode": "stochastic"},
    "stochastic-deterministic": {"cuda_plan": "auto,hybrid:off", "quant_mode": "stochastic", "deterministic": True},
    "monotone": {"quant_mode": "fixedpoint", "monotone_constraints": [1] + [0] * (NUM_FEATURES - 1)},
    "cegb": {
        "quant_mode": "fixedpoint",
        "cegb_penalty_split": 1e-5,
        "cegb_penalty_feature_coupled": [1.0] * NUM_FEATURES,
    },
}


def _internal_nodes(node):
    if "split_index" in node:
        yield node
        yield from _internal_nodes(node["left_child"])
        yield from _internal_nodes(node["right_child"])


def _weight(node):
    return node["internal_weight"] if "split_index" in node else node["leaf_weight"]


@pytest.mark.parametrize("extra", CASES.values(), ids=CASES.keys())
def test_split_by_split_trees_repeat_and_weigh_their_children(extra):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((20000, NUM_FEATURES))
    y = (X[:, 0] + X[:, 1] * X[:, 2] + rng.standard_normal(len(X)) > 0).astype(np.float32)
    params = {
        "objective": "binary",
        "device_type": "cuda",
        "use_quantized_grad": True,
        "num_leaves": 31,
        "seed": 1,
        "num_threads": 2,
        "verbose": -1,
        **extra,
    }
    dataset = flc.Dataset(X, label=y, params=params)
    texts = set()
    for _ in range(FITS):
        booster = flc.train(params, dataset, num_boost_round=20)
        texts.add(booster.model_to_string().split("\nparameters:")[0])
        for tree in booster.dump_model()["tree_info"]:
            for node in _internal_nodes(tree["tree_structure"]):
                children = _weight(node["left_child"]) + _weight(node["right_child"])
                assert node["internal_weight"] == pytest.approx(children, rel=1e-3)
    assert len(texts) == 1
