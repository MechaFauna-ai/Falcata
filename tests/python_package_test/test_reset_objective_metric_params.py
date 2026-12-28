"""reset_parameter of an objective or metric parameter takes effect.

The objective and the metrics copy their parameters (alpha, sigmoid, scale_pos_weight, eval_at, ...) when they are
built, and a reset rebuilt them only when it named ``objective``. A reset of only such a parameter was silently
ignored: training went on with the old value.
"""

import os

import numpy as np
import pytest

import falcata as flc

# device_type=cpu: the reset semantics are device independent; pinned so the exact comparison holds
BASE = {
    "device_type": "cpu",
    "deterministic": True,
    "num_threads": 1,
    "num_leaves": 7,
    "min_data_in_leaf": 5,
    "verbose": -1,
}


def _data():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(1500, 5))
    y = x[:, 0] + np.sin(x[:, 1]) + rng.standard_t(2, size=1500) * 0.5
    counts = rng.poisson(np.exp(x[:, 0] * 0.5)).astype(float)
    return x, y, counts


@pytest.mark.parametrize(
    ("objective", "label", "before", "after"),
    [
        ("quantile", "y", {"alpha": 0.9}, {"alpha": 0.2}),
        ("huber", "y", {"alpha": 0.5}, {"alpha": 3.0}),
        ("fair", "y", {"fair_c": 1.0}, {"fair_c": 0.1}),
        ("regression", "y", {"reg_sqrt": False}, {"reg_sqrt": True}),
        ("tweedie", "counts", {"tweedie_variance_power": 1.2}, {"tweedie_variance_power": 1.8}),
        ("poisson", "counts", {"poisson_max_delta_step": 0.7}, {"poisson_max_delta_step": 0.1}),
        ("binary", "binary", {"scale_pos_weight": 1.0}, {"scale_pos_weight": 5.0}),
        ("binary", "binary", {"sigmoid": 1.0}, {"sigmoid": 3.0}),
        ("binary", "binary", {"is_unbalance": False}, {"is_unbalance": True}),
    ],
)
def test_reset_objective_parameter_matches_continued_training(objective, label, before, after):
    x, y, counts = _data()
    target = {"y": y, "counts": counts, "binary": (y > 0.5).astype(float)}[label]
    booster = flc.train(
        {**BASE, "objective": objective, **before},
        flc.Dataset(x, target, free_raw_data=False),
        num_boost_round=3,
        keep_training_booster=True,
    )
    initial = booster.model_to_string()
    booster.reset_parameter(after)
    for _ in range(4):
        booster.update()
    expected = flc.train(
        {**BASE, "objective": objective, **after},
        flc.Dataset(x, target),
        num_boost_round=4,
        init_model=flc.Booster(model_str=initial),
    )
    np.testing.assert_allclose(
        booster.predict(x, raw_score=True), expected.predict(x, raw_score=True), rtol=0, atol=1e-12
    )


def test_reset_eval_at_rebuilds_metrics():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(600, 4))
    y = np.clip(np.round(x[:, 0] + 1), 0, 3)
    group = [20] * 30
    train = flc.Dataset(x, y, group=group, free_raw_data=False)
    valid = flc.Dataset(x, y, group=group, reference=train)
    params = {**BASE, "objective": "lambdarank", "metric": "ndcg", "eval_at": [1, 3]}
    booster = flc.Booster(params, train)
    booster.add_valid(valid, "valid")
    booster.update()
    assert [name for _, name, _, _ in booster.eval_valid()] == ["ndcg@1", "ndcg@3"]
    booster.reset_parameter({"eval_at": [2]})
    assert [name for _, name, _, _ in booster.eval_valid()] == ["ndcg@2"]
    assert [name for _, name, _, _ in booster.eval_train()] == ["ndcg@2"]


def test_reset_objective_parameter_on_loaded_model():
    x, y, _ = _data()
    booster = flc.train({**BASE, "objective": "quantile", "alpha": 0.9}, flc.Dataset(x, y), num_boost_round=2)
    loaded = flc.Booster(model_str=booster.model_to_string())
    # a model-loaded booster has no objective to rebuild; the reset only updates its config, as before
    loaded.reset_parameter({"alpha": 0.5})
    np.testing.assert_array_equal(loaded.predict(x), booster.predict(x))


@pytest.mark.parametrize("boosting", ["gbdt", "rf"])
@pytest.mark.parametrize("objective", ["lambdarank", "rank_xendcg"])
def test_reset_metric_parameter_keeps_objective_state(boosting, objective):
    rng = np.random.default_rng(5)
    x = rng.normal(size=(600, 4))
    y = np.clip(np.round(x[:, 0] + 1), 0, 3)
    position = np.tile(np.arange(20), 30)
    params = {
        **BASE,
        "boosting": boosting,
        "bagging_freq": 1,
        "bagging_fraction": 0.7,
        "objective": objective,
        "metric": "ndcg",
        "eval_at": [1, 3],
        "objective_seed": 4,
    }

    def boosted(reset):
        booster = flc.Booster(params, flc.Dataset(x, y, group=[20] * 30, position=position))
        for i in range(6):
            if reset and i == 3:
                # evaluation only: the objective (position biases, rank_xendcg generators) must carry on as is
                booster.reset_parameter({"eval_at": [2]})
            booster.update()
        return booster.predict(x, raw_score=True)

    np.testing.assert_array_equal(boosted(reset=True), boosted(reset=False))


# rf, dart and multi-GPU training have more to reset than GBDT: rf computes its gradients only here, so skipping its part
# of the reset left the later trees on the old objective
FOREST = {
    "objective": "quantile",
    "alpha": 0.5,
    "bagging_freq": 1,
    "bagging_fraction": 0.7,
    "drop_rate": 0.5,
    "skip_drop": 0.0,
    "device_type": "cuda" if os.environ.get("TASK", "") == "cuda" else "cpu",
    "quant_mode": "none",
    "deterministic": True,
    "cuda_plan": "auto,nonquant_deterministic:on",
    "num_threads": 2,
    "verbose": -1,
}


def _forest(params, resets=None, num_trees=9):
    """Train with ``resets``, a map from the number of trees before a reset to its parameters."""
    x, y, _ = _data()
    booster = flc.Booster({**FOREST, **params}, flc.Dataset(x, y + 10))
    for i in range(num_trees):
        if resets and i in resets:
            booster.reset_parameter(resets[i])
        booster.update()
    kept = booster._Booster__inner_predict(data_idx=0)
    np.testing.assert_allclose(kept, booster.predict(x), rtol=1e-5, atol=1e-5)
    return booster, x


@pytest.mark.parametrize("boosting", ["gbdt", "rf", "dart"])
def test_reset_before_the_first_tree_equals_a_new_booster(boosting):
    changed, x = _forest({"boosting": boosting}, {0: {"alpha": 0.9}})
    fresh, _ = _forest({"boosting": boosting, "alpha": 0.9})
    np.testing.assert_array_equal(changed.predict(x), fresh.predict(x))


@pytest.mark.parametrize("boost_from_average", [False, True])
def test_rf_trees_after_a_reset_use_the_new_objective(boost_from_average):
    """The trees of a forest do not depend on each other, so the later ones equal those of a forest with this alpha."""
    params = {"boosting": "rf", "boost_from_average": boost_from_average}
    changed, x = _forest(params, {3: {"alpha": 0.9}})
    for alpha, part in ((0.5, {"num_iteration": 3}), (0.9, {"start_iteration": 3, "num_iteration": 6})):
        forest, _ = _forest({**params, "alpha": alpha})
        np.testing.assert_allclose(changed.predict(x, **part), forest.predict(x, **part), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(("before", "after"), [(True, False), (False, True)])
def test_rf_reset_boost_from_average_takes_effect(before, after):
    changed, x = _forest({"boosting": "rf", "boost_from_average": before}, {0: {"boost_from_average": after}})
    fresh, _ = _forest({"boosting": "rf", "boost_from_average": after})
    np.testing.assert_array_equal(changed.predict(x), fresh.predict(x))


def test_rf_refused_custom_objective_keeps_previous_objective():
    x, y, _ = _data()
    yb = (y > 0.5).astype(float)
    params = {**FOREST, "boosting": "rf", "objective": "binary"}
    boosters = [flc.Booster(params, flc.Dataset(x, yb)) for _ in range(2)]
    for i in range(6):
        if i == 3:
            with pytest.raises(flc.basic.FalcataError, match="custom objective"):
                boosters[0].reset_parameter({"objective": "none"})
        for booster in boosters:
            booster.update()
    np.testing.assert_array_equal(boosters[0].predict(x), boosters[1].predict(x))


@pytest.mark.parametrize("boost_from_average", [False, True])
@pytest.mark.parametrize("boosting", ["gbdt", "rf", "dart"])
def test_refused_reset_of_an_objective_parameter_changes_nothing(boosting, boost_from_average):
    params = {"boosting": boosting, "boost_from_average": boost_from_average}
    x, y, _ = _data()
    boosters = [flc.Booster({**FOREST, **params}, flc.Dataset(x, y + 10)) for _ in range(2)]
    for i in range(8):
        if i == 3:  # the wrong number of constraints is noticed only after the new objective is in place
            with pytest.raises(flc.basic.FalcataError, match="monotone_constraints"):
                boosters[0].reset_parameter({"alpha": 0.9, "monotone_constraints": [1]})
        for booster in boosters:
            booster.update()
    # on CUDA dart starts with an empty cache of leaf values again, which rounds the kept scores differently
    atol = 1e-12 if boosting == "dart" and FOREST["device_type"] == "cuda" else 0
    np.testing.assert_allclose(boosters[0].predict(x), boosters[1].predict(x), rtol=0, atol=atol)
