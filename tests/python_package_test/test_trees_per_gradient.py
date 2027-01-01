# coding: utf-8
"""trees_per_gradient: K boosting iterations grown on the same gradients (gradient-batched boosting)."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import falcata as flc

DEVICES = ["cpu", "cuda"] if os.environ.get("TASK", "") == "cuda" else ["cpu"]
FIXTURE = Path(__file__).parent / "fixtures" / "trees_per_gradient"


def _data(rows=3000, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((rows, 8)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] * X[:, 2] + 0.5 * rng.standard_normal(rows)).astype(np.float32)
    return X, y


def _params(device, **extra):
    params = {
        "objective": "regression",
        "device_type": device,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "feature_fraction": 0.6,
        "deterministic": True,
        "verbosity": -1,
    }
    params.update(extra)
    return params


def _train(params, rounds=12, X=None, y=None, **kwargs):
    if X is None:
        X, y = _data()
    return flc.train(params, flc.Dataset(X, label=y, params=dict(params)), rounds, **kwargs)


def _trees(booster):
    """The model text without the parameter block, which records how it was trained."""
    return booster.model_to_string().split("\nparameters:")[0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("extra", [{}, {"bagging_fraction": 0.7, "bagging_freq": 1}, {"boosting": "dart"}])
def test_one_tree_per_gradient_is_the_default(device, extra):
    default = _train(_params(device, **extra))
    one = _train(_params(device, trees_per_gradient=1, **extra))
    assert one.model_to_string() == default.model_to_string()
    assert "trees_per_gradient" not in default.model_to_string()


def test_existing_model_file_predicts_unchanged():
    """The fixture was written and scored by a build without trees_per_gradient."""
    booster = flc.Booster(model_file=FIXTURE / "model.txt")
    X = np.loadtxt(FIXTURE / "rows.txt", dtype=np.float64)
    expected = np.loadtxt(FIXTURE / "predictions.txt", dtype=np.float64)
    np.testing.assert_array_equal(booster.predict(X), expected)


@pytest.mark.parametrize("extra", [{}, {"bagging_fraction": 0.3, "bagging_freq": 1}])
def test_batch_reuses_the_gradients_of_its_first_iteration(extra):
    """The built-in objective with trees_per_gradient=K is a custom objective that returns cached gradients for K calls."""
    X, y = _data()
    k = 4
    shared = dict(num_leaves=15, feature_fraction=0.6, verbosity=-1, boost_from_average=False, **extra)

    def cached_l2():
        state = {"calls": 0, "grad": None}

        def objective(preds, train_data):
            if state["calls"] % k == 0:
                state["grad"] = (preds - train_data.get_label()).astype(np.float32)
            state["calls"] += 1
            return state["grad"], np.ones_like(state["grad"])

        return objective

    weight = np.ones(len(y), dtype=np.float32)
    built_in = flc.train(
        dict(shared, objective="regression", learning_rate=0.1, trees_per_gradient=k),
        flc.Dataset(X, label=y, weight=weight),
        11,
    )
    oracle = flc.train(
        dict(shared, objective=cached_l2(), learning_rate=0.1),
        flc.Dataset(X, label=y, weight=weight),
        11,
    )
    np.testing.assert_array_equal(built_in.predict(X, raw_score=True), oracle.predict(X, raw_score=True))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("learning_rate", "shrinkage"), [(0.05, 0.05), (0.5, 0.25)])
def test_shrinkage_is_capped_at_one_over_k(device, learning_rate, shrinkage):
    booster = _train(_params(device, trees_per_gradient=4, learning_rate=learning_rate), rounds=6)
    trees = booster.dump_model()["tree_info"]
    # the first tree carries the initial score as a bias, which resets its shrinkage to 1
    assert [tree["shrinkage"] for tree in trees[1:]] == [shrinkage] * 5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"bagging_fraction": 0.7, "bagging_freq": 1},
        {"objective": "multiclass", "num_class": 3},
        {"objective": "regression_l1"},
        {"extra_trees": True, "feature_fraction": 1.0},
    ],
)
def test_batched_training_learns(device, extra):
    X, y = _data()
    if extra.get("objective") == "multiclass":
        y = np.digitize(y, [-0.5, 0.5]).astype(np.float32)
    short = _train(_params(device, trees_per_gradient=3, **extra), rounds=3, X=X, y=y)
    long = _train(_params(device, trees_per_gradient=3, **extra), rounds=30, X=X, y=y)

    def loss(booster):
        pred = booster.predict(X)
        if pred.ndim == 2:
            return -np.mean(np.log(pred[np.arange(len(y)), y.astype(int)]))
        return np.mean((pred - y) ** 2)

    assert loss(long) < loss(short)


@pytest.mark.parametrize("device", DEVICES)
def test_early_stopping_and_rollback_start_a_new_batch(device):
    X, y = _data()
    X_valid, y_valid = _data(seed=8)
    params = _params(device, trees_per_gradient=4, learning_rate=0.3, num_leaves=31)
    train_set = flc.Dataset(X, label=y)
    booster = flc.train(
        params,
        train_set,
        200,
        valid_sets=[flc.Dataset(X_valid, label=y_valid, reference=train_set)],
        callbacks=[flc.early_stopping(5, verbose=False)],
    )
    assert 0 < booster.best_iteration < 200
    stepped = flc.Booster(params=params, train_set=flc.Dataset(X, label=y))
    for _ in range(6):
        stepped.update()
    stepped.rollback_one_iter()
    stepped.update()
    assert stepped.current_iteration() == 6


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"boosting": "rf", "bagging_fraction": 0.7, "bagging_freq": 1}, "boosting=gbdt"),
        ({"boosting": "dart"}, "boosting=gbdt"),
        ({"data_sample_strategy": "goss"}, "data_sample_strategy"),
        ({"feature_fraction": 1.0}, "same tree"),
        ({"feature_fraction": 1.0, "bagging_fraction": 0.7, "bagging_freq": 2}, "same tree"),
        ({"feature_fraction": 1.0, "honest": True, "honest_fixed_separation": True}, "same tree"),
        ({"feature_fraction": 1.0, "pos_bagging_fraction": 0.5, "bagging_freq": 1}, "same tree"),
        ({"feature_fraction": 1.0, "cat_random_search": 10}, "same tree"),
    ],
)
def test_refused_settings(extra, message):
    with pytest.raises(flc.basic.FalcataError, match=message):
        _train(_params("cpu", trees_per_gradient=2, **extra), rounds=2)


def test_custom_objective_is_refused():
    def objective(preds, train_data):
        return preds - train_data.get_label(), np.ones_like(preds)

    with pytest.raises(flc.basic.FalcataError, match="custom objective"):
        _train(_params("cpu", trees_per_gradient=2, objective=objective), rounds=2)


def test_row_mult_is_refused():
    X, y = _data()
    booster = flc.Booster(params=_params("cpu", trees_per_gradient=2), train_set=flc.Dataset(X, label=y))
    with pytest.raises(flc.basic.FalcataError, match="row_mult"):
        booster.set_row_mult(np.ones(len(y), dtype=np.uint8))


def test_a_refused_call_leaves_the_booster_as_it_was():
    X, y = _data()
    booster = flc.Booster(params=_params("cpu", trees_per_gradient=4), train_set=flc.Dataset(X, label=y))
    booster.update()
    with pytest.raises(flc.basic.FalcataError, match="custom objective"):
        booster.update(fobj=lambda preds, train_data: (preds, np.ones_like(preds)))
    with pytest.raises(flc.basic.FalcataError, match="same tree"):
        booster.reset_parameter({"objective": "regression_l1", "feature_fraction": 1.0})
    booster.update()
    assert "objective=regression\n" in booster.model_to_string()
    assert booster.current_iteration() == 2


def test_a_reset_refused_for_row_mult_keeps_the_objective():
    X, y = _data()
    booster = flc.Booster(params=_params("cpu"), train_set=flc.Dataset(X, label=y))
    booster.set_row_mult((np.arange(len(y)) % 3 > 0).astype(np.uint8))
    with pytest.raises(flc.basic.FalcataError, match="row_mult"):
        booster.reset_parameter({"objective": "huber", "trees_per_gradient": 4})
    booster.update()
    assert "objective=regression\n" in booster.model_to_string()


@pytest.mark.skipif("cuda" not in DEVICES, reason="requires CUDA-enabled Falcata build (set TASK=cuda)")
def test_a_bag_that_can_take_every_row():
    X, y = _data(rows=100)

    def train(plan):
        params = _params(
            "cuda",
            trees_per_gradient=4,
            bagging_fraction=0.98,
            bagging_freq=1,
            bagging_seed=1,
            min_data_in_leaf=1,
            quant_mode="none",
            cuda_plan=plan,
        )
        return _trees(_train(params, rounds=8, X=X, y=y))

    assert train("auto") == train("auto,forest_batched:0")


@pytest.mark.skipif("cuda" not in DEVICES, reason="requires CUDA-enabled Falcata build (set TASK=cuda)")
def test_a_failed_group_is_grown_again_on_the_same_gradients():
    """FALCATA_TEST_FOREST_OOM_GROUP counts the groups of a process: run in its own."""
    code = """
import numpy as np, falcata as flc
rng = np.random.default_rng(7)
X = rng.standard_normal((3000, 8)).astype(np.float32)
y = X[:, 0] + X[:, 1] * X[:, 2]
params = dict(objective="regression", device_type="cuda", num_leaves=15, feature_fraction=0.6, verbosity=-1,
              deterministic=True, quant_mode="none", trees_per_gradient=4)
booster = flc.Booster(params=params, train_set=flc.Dataset(X, label=y))
failures = 0
while booster.current_iteration() < 9 and failures < 5:
    try:
        booster.update()
    except flc.basic.FalcataError:
        failures += 1
print("RESULT", failures, booster.model_to_string().split("\\nparameters:")[0].replace("\\n", "|"))
"""

    def run(**env):
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=dict(os.environ, **env),
            capture_output=True,
            text=True,
            check=True,
            timeout=300,
        )
        line = next(line for line in result.stdout.splitlines() if line.startswith("RESULT "))
        return line.split(" ", 2)[1:]

    clean = run()
    failed = run(FALCATA_TEST_FOREST_OOM_GROUP="0")
    assert clean[0] == "0"
    assert failed[0] == "1"
    assert failed[1] == clean[1]


@pytest.mark.parametrize("device", DEVICES)
def test_reloaded_batched_model_refits_like_the_original(device):
    X, y = _data()
    booster = _train(_params(device, trees_per_gradient=4, learning_rate=0.5), rounds=9)
    reloaded = flc.Booster(model_str=booster.model_to_string())
    assert reloaded.params["trees_per_gradient"] == 4
    np.testing.assert_array_equal(
        reloaded.refit(X, y, decay_rate=0.0).predict(X), booster.refit(X, y, decay_rate=0.0).predict(X)
    )


@pytest.mark.parametrize("policy", ["fold_ids", "base_row_mult"])
def test_cpu_ensemble_refuses_row_multiplicities(policy):
    X, y = _data()
    rows = {"fold_ids": np.arange(len(y)) % 2, "base_row_mult": np.ones(len(y), dtype=np.uint8)}[policy]
    ensemble = flc.Ensemble(
        params=_params("cpu", trees_per_gradient=4),
        members=flc.Bags(k=2, rows=None),
        num_boost_round=4,
    )
    with pytest.raises(flc.basic.FalcataError, match="trees_per_gradient"):
        ensemble.fit(X, y, **{policy: rows})


@pytest.mark.skipif("cuda" not in DEVICES, reason="requires CUDA-enabled Falcata build (set TASK=cuda)")
@pytest.mark.parametrize("quant_mode", ["none", "stochastic", "fixedpoint"])
@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"bagging_fraction": 0.7, "bagging_freq": 1},
        {"objective": "multiclass", "num_class": 3, "bagging_fraction": 0.8, "bagging_freq": 1},
        {"objective": "regression_l1"},
        {"extra_trees": True},
    ],
)
def test_trees_grown_together_are_the_trees_grown_one_at_a_time(extra, quant_mode):
    X, y = _data()
    if extra.get("objective") == "multiclass":
        y = np.digitize(y, [-0.5, 0.5]).astype(np.float32)
    params = _params("cuda", trees_per_gradient=4, quant_mode=quant_mode, **extra)
    # fixed-point error feedback carries a residual from tree to tree, which keeps growth one at a time
    plan_of_all = "auto,quant_ef:0" if quant_mode == "fixedpoint" else "auto"
    X_valid, y_valid = _data(seed=8)
    if extra.get("objective") == "multiclass":
        y_valid = np.digitize(y_valid, [-0.5, 0.5]).astype(np.float32)

    def train(plan):
        train_set = flc.Dataset(X, label=y, params=dict(params))
        scores = {}
        booster = flc.train(
            dict(params, cuda_plan=plan),
            train_set,
            23,
            valid_sets=[flc.Dataset(X_valid, label=y_valid, reference=train_set)],
            callbacks=[flc.record_evaluation(scores)],
        )
        return _trees(booster), scores

    together = train(plan_of_all)
    one_at_a_time = train(plan_of_all + ",forest_batched:0")
    assert together == one_at_a_time


@pytest.mark.skipif("cuda" not in DEVICES, reason="requires CUDA-enabled Falcata build (set TASK=cuda)")
def test_a_batch_grows_on_several_slots():
    """The comparisons with cuda_plan=forest_batched:0 mean nothing unless the default plan groups the trees."""
    code = """
import numpy as np, falcata as flc
rng = np.random.default_rng(7)
X = rng.standard_normal((3000, 8)).astype(np.float32)
params = dict(objective="regression", device_type="cuda", feature_fraction=0.6, verbosity=-1, quant_mode="none",
              trees_per_gradient=4)
flc.train(params, flc.Dataset(X, label=X[:, 0]), 9)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=dict(os.environ, FALCATA_DEBUG="diag"),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[forest-diag] slot 1 init" in result.stderr


@pytest.mark.skipif("cuda" not in DEVICES, reason="requires CUDA-enabled Falcata build (set TASK=cuda)")
def test_rollback_and_reset_inside_a_group():
    X, y = _data()

    def train(plan):
        params = _params(
            "cuda", trees_per_gradient=8, bagging_fraction=0.7, bagging_freq=1, quant_mode="none", cuda_plan=plan
        )
        booster = flc.Booster(params=params, train_set=flc.Dataset(X, label=y))
        for _ in range(4):
            booster.update()
        booster.rollback_one_iter()
        booster.update()
        booster.reset_parameter({"learning_rate": 0.05})
        booster.update()
        booster.reset_parameter({"num_leaves": 7})
        for _ in range(12):
            booster.update()
        return _trees(booster)

    assert train("auto") == train("auto,forest_batched:0")


@pytest.mark.skipif("cuda" not in DEVICES, reason="requires CUDA-enabled Falcata build (set TASK=cuda)")
@pytest.mark.parametrize(
    "reset",
    [
        {"learning_rate": 0.05},
        {"num_leaves": 31},
        {"feature_fraction": 0.9},
        {"lambda_l2": 5.0},
        {"trees_per_gradient": 3},
    ],
)
def test_parameter_reset_and_new_training_data_inside_a_group(reset):
    X, y = _data()
    X_other, y_other = _data(seed=9)

    def train(plan):
        params = _params(
            "cuda", trees_per_gradient=8, bagging_fraction=0.7, bagging_freq=1, quant_mode="none", cuda_plan=plan
        )
        train_set = flc.Dataset(X, label=y, params=dict(params))
        booster = flc.Booster(params=params, train_set=train_set)
        for _ in range(4):
            booster.update()
        booster.reset_parameter(reset)
        for _ in range(6):
            booster.update()
        booster.update(train_set=flc.Dataset(X_other, label=y_other, reference=train_set))
        for _ in range(5):
            booster.update()
        return _trees(booster)

    assert train("auto") == train("auto,forest_batched:0")


@pytest.mark.skipif("cuda" not in DEVICES, reason="requires CUDA-enabled Falcata build (set TASK=cuda)")
@pytest.mark.parametrize(
    ("objective", "trees_per_gradient"), [("regression", 4), ("binary", 4), ("multiclass", 2), ("multiclass", 4)]
)
def test_batched_ensemble_member_is_the_standalone_model(objective, trees_per_gradient):
    X, y = _data()
    extra = {}
    if objective == "binary":
        y = (y > 0).astype(np.float32)
    elif objective == "multiclass":
        y = np.digitize(y, np.quantile(y, [1 / 3, 2 / 3])).astype(np.float32)
        extra = {"num_class": 3}
    params = _params(
        "cuda",
        objective=objective,
        trees_per_gradient=trees_per_gradient,
        learning_rate=0.5,
        quant_mode="stochastic",
        **extra,
    )
    dataset = flc.Dataset(X, label=y, params=dict(params))
    ensemble = flc.Ensemble(
        params=params,
        members=flc.Bags(k=3, rows=None, seeds="per_member", base_seed=100),
        feature_sampling="per_member",
        num_boost_round=11,
    ).fit(dataset)
    for k, member in enumerate(ensemble.boosters_):
        seeds = {"bagging_seed": 100 + k, "feature_fraction_seed": 100 + k, "extra_seed": 100 + k}
        standalone = flc.train(dict(params, **seeds), dataset, 11)
        np.testing.assert_array_equal(member.predict(X, raw_score=True), standalone.predict(X, raw_score=True))


@pytest.mark.skipif("cuda" not in DEVICES, reason="requires CUDA-enabled Falcata build (set TASK=cuda)")
@pytest.mark.parametrize("objective", ["multiclass", "regression"])
def test_batched_member_starts_a_new_batch_after_an_empty_bag(objective):
    y = (np.arange(24) % 3).astype(np.float32)
    X = np.eye(3, dtype=np.float32)[y.astype(int)]
    params = _params(
        "cuda",
        objective=objective,
        **({"num_class": 3} if objective == "multiclass" else {}),
        trees_per_gradient=2,
        learning_rate=0.5,
        feature_fraction=1.0,
        bagging_freq=1,
        bagging_fraction=0.125,
        min_data_in_leaf=1,
        min_data_in_bin=1,
        num_leaves=2,
        quant_mode="none",
    )
    dataset = flc.Dataset(X, label=y, params=dict(params))
    # the bag of seed 153 has no row in round 1 and rows of every class in rounds 2 and 3
    ensemble = flc.Ensemble(
        params=params, members=flc.Bags(k=1, rows=None, seeds="per_member", base_seed=153), num_boost_round=3
    ).fit(dataset)
    standalone = flc.train(dict(params, bagging_seed=153, feature_fraction_seed=153, extra_seed=153), dataset, 3)
    raw = standalone.predict(X, raw_score=True)
    np.testing.assert_array_equal(ensemble.boosters_[0].predict(X, raw_score=True), raw)
