# coding: utf-8
"""A reset of max_cat_to_onehot changes the categorical split search of the next tree.

The CUDA learner chose one-hot or sorted search per feature when it was created and kept that choice.
"""

import os

import numpy as np
import pytest

import falcata as flc

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="set TASK=cuda")),
]


def _train(device, vector, first, then):
    """Two rounds; the numbers of categories on the smaller side of the two trees' only split."""
    rng = np.random.default_rng(0)
    category = rng.integers(0, 8, size=4000)
    y = np.array([3.0, 3, 3, -3, -3, -3, 0, 0])[category] + rng.normal(scale=0.1, size=4000)
    params = {
        "objective": "regression",
        "device_type": device,
        "quant_mode": "none",
        "num_leaves": 2,
        "min_data_per_group": 1,
        "cat_smooth": 1.0,
        "learning_rate": 0.5,
        "max_cat_to_onehot": first,
        "verbosity": -1,
    }
    if vector:
        params.update(objective="multi_regression", tree_mode="vector_leaf", num_class=2)
        y = np.stack([y, y], axis=1)
    data = flc.Dataset(category[:, None].astype(float), y, categorical_feature=[0])
    booster = flc.Booster(params, data)
    booster.update()
    booster.reset_parameter({"max_cat_to_onehot": then})
    booster.update()
    left = [len(t["tree_structure"]["threshold"].split("||")) for t in booster.dump_model()["tree_info"]]
    return [min(n, 8 - n) for n in left]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("vector", [False, True], ids=["scalar", "vector_leaf"])
def test_reset_of_max_cat_to_onehot_changes_the_next_tree(vector, device):
    first, second = _train(device, vector, 4, 50)
    assert first > 1
    assert second == 1
    first, second = _train(device, vector, 50, 4)
    assert first == 1
    assert second > 1
