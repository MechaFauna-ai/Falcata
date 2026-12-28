"""Every option of multi-target vector leaves with every tree mode: either training refuses the pair, or the option
changes the model. A pair that trains the model of the mode alone is an option that is ignored without a message.
"""

import os

import numpy as np
import pytest

import falcata as flc

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="set TASK=cuda")),
]

OPTIONS = {
    "lambda_l1": {"lambda_l1": 20.0},
    "lambda_l2": {"lambda_l2": 50.0},
    "max_delta_step": {"max_delta_step": 0.2},
    "path_smooth": {"path_smooth": 50.0},
    "min_gain_to_split": {"min_gain_to_split": 5000.0},
    "extra_trees": {"extra_trees": True},
    "feature_fraction_bynode": {"feature_fraction_bynode": 0.4},
    "post_prune_gamma": {"post_prune_gamma": 600.0},
    "monotone_constraints": {"monotone_constraints": [-1, 1, 0, 0]},
    "interaction_constraints": {"interaction_constraints": [[0, 1], [2, 3]]},
    "cat_random_search": {"cat_random_search": 3},
    "missing_value_policy": {"missing_value_policy": "local_imputation"},
    "target_weights": {"target_weights": [0.1, 1.0, 5.0]},
    "bagging": {"bagging_fraction": 0.5, "bagging_freq": 1},
}
MODES = {
    "leaf-wise": {},
    "level-wise": {"max_depth": 3, "num_leaves": 8},
    "quantized": {"quant_mode": "fixedpoint"},
    "quantized_renewed": {"quant_mode": "fixedpoint", "quant_train_renew_leaf": True},
    "sketched": {"sketch_method": "random_sample", "sketch_outputs": 2},
    "dart": {"boosting": "dart", "drop_rate": 0.5, "skip_drop": 0.0},
    "rf": {"boosting": "rf", "feature_fraction": 0.7},
    "oblivious": {"tree_growth": "oblivious", "max_depth": 3},
    "oblique": {"split_axis": "sparse_oblique"},
    "honest": {"honest": True},
    "linear_tree": {"linear_tree": True},
    "linear_split_gain": {"linear_tree": True, "linear_split_gain": True},
    **{f"era_split_{mode}": {"era_split_mode": mode} for mode in ("mean", "boltzmann", "directional")},
    "era_corr": {"objective": "era_corr"},
    "era_sharpe": {"objective": "era_sharpe"},
}
MODES.update(
    {
        f"oblivious_{name}": {**MODES["oblivious"], **mode}
        for name, mode in MODES.items()
        if name not in ("leaf-wise", "level-wise", "oblivious")
    }
)
ALWAYS_TRAIN = ("leaf-wise", "level-wise", "quantized", "quantized_renewed", "sketched", "dart", "rf")
OBLIVIOUS_TRAINS = ("oblivious", *(f"oblivious_{name}" for name in ALWAYS_TRAIN[2:]))
OBLIVIOUS_REFUSES = {
    "post_prune_gamma",
    "monotone_constraints",
    "interaction_constraints",
    "cat_random_search",
    "missing_value_policy",
}


def _data():
    rng = np.random.default_rng(1)
    n = 1200
    X = rng.normal(size=(n, 4))
    X[:, 3] = rng.integers(0, 12, n)
    X[rng.random(n) < 0.3, 1] = np.nan
    effect = (
        np.nan_to_num(X[:, :3], nan=1.5) @ rng.normal(size=(3, 3)) + 2 * rng.normal(size=(12, 3))[X[:, 3].astype(int)]
    )
    return X, effect + X[:, :1] * X[:, 2:3] + rng.normal(size=(n, 3)), np.repeat(np.arange(12), n // 12)


def _train(device, categorical, *changes):
    """The predictions, or None if a parameter is refused."""
    X, Y, era = _data()
    params = {
        "objective": "multi_regression",
        "num_class": 3,
        "tree_mode": "vector_leaf",
        "device_type": device,
        "quant_mode": "none",
        "num_leaves": 12,
        "min_data_per_group": 5,
        "cat_smooth": 1.0,
        "metric": "none",
        "seed": 1,
        "num_threads": 2,
        "verbosity": -1,
    }
    for change in changes:
        params.update(change)
    try:
        data = flc.Dataset(X, Y, era=era, categorical_feature=categorical, params=params)
        return flc.train(params, data, 4).predict(X, raw_score=True)
    except flc.basic.FalcataError as error:
        if not any(word in str(error) for word in ("support", "require", "needs", "only", "cannot", "must")):
            raise  # not a refusal
        return None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "categorical", [[3], []], ids=["categorical", "numerical"]
)  # some modes need numerical features
@pytest.mark.parametrize("mode", list(MODES))
def test_an_option_is_refused_or_changes_the_model(mode, categorical, device):
    alone = _train(device, categorical, MODES[mode])
    if mode in ALWAYS_TRAIN + OBLIVIOUS_TRAINS:
        assert alone is not None
    options = {name: option for name, option in OPTIONS.items() if categorical or name != "cat_random_search"}
    both = {name: _train(device, categorical, MODES[mode], option) for name, option in options.items()}
    trained = {name for name, prediction in both.items() if prediction is not None}
    if alone is None:
        assert trained == set()  # an option must not lift the refusal of the mode
        return
    assert [name for name in trained if np.array_equal(both[name], alone)] == []
    if mode in ALWAYS_TRAIN:
        assert trained == set(options)
    if mode in OBLIVIOUS_TRAINS:
        assert trained == set(options) - OBLIVIOUS_REFUSES
    elif mode.startswith("oblivious_"):
        assert trained == set()
