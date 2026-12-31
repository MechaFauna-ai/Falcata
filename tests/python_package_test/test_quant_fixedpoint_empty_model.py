"""Fixed-point quantized training must not return a model without a split under very unequal class weights.

Its hessian ridge costs a split about 4 * (max hessian / quant_bins) * (G/H)**2 of gain. The starting score ignores
scale_pos_weight, so G/H is near 2 at the root while the gain of a real split shrinks with the class weight. While a
single-output model has no split, such a tree is grown without the ridge. That model is then grown without it
throughout, with the automatic step limit of full precision.
"""

from os import getenv

import numpy as np
import pytest

import falcata as flc

UNREACHABLE = 1e30
DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(getenv("TASK", "") != "cuda", reason="needs a CUDA build")),
]


def _data(seed, rows=9600, test_rows=20000):
    rng = np.random.default_rng(seed)

    def features(n):
        X = rng.integers(-6, 7, size=(n, 5)).astype(np.float64)
        for j, categories in enumerate((64, 12)):
            p = 1.0 / np.arange(1, categories + 1) ** 1.2
            X[:, j] = rng.choice(categories, size=n, p=p / p.sum())
        return X

    X = features(rows * 5 // 4)[:rows]
    w = rng.standard_normal(5)
    rng.standard_normal((5, 7))  # keeps the draws of the data the empty models were found on
    X_test = features(test_rows)
    threshold = np.quantile(X @ w, 0.5)
    return X, (X @ w > threshold).astype(float), X_test, (X_test @ w > threshold).astype(float)


def _weighted(y, share):
    """scale_pos_weight that gives class 1 this share of the total weight."""
    return float(share / (1 - share) * (y == 0).sum() / (y == 1).sum())


def _auc(prediction, y):
    order = np.argsort(prediction, kind="mergesort")
    _, inverse, counts = np.unique(prediction[order], return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    positives = y.sum()
    return (ranks[y[order] == 1].sum() - positives * (positives + 1) / 2) / (positives * (len(y) - positives))


def _params(device, **extra):
    params = {
        "objective": "binary",
        "device_type": device,
        "num_leaves": 255,
        "min_data_in_leaf": 1,
        "seed": 42,
        "num_threads": 2,
        "verbose": -1,
    }
    params.update(extra)
    return params


def _train(params, X, y, rounds=10, **kwargs):
    return flc.train(params, flc.Dataset(X, label=y, params=params, categorical_feature=[0, 1]), rounds, **kwargs)


def _train_logged(*args, **kwargs):
    log = _Log()
    previous = flc.basic._LOGGER
    flc.register_logger(log)
    try:
        booster = _train(*args, **kwargs)
    finally:
        flc.register_logger(previous)
    return booster, "".join(log.lines)


def _largest_leaf(booster):
    def walk(node):
        if "leaf_value" in node:
            return abs(node["leaf_value"])
        return max(walk(node["left_child"]), walk(node["right_child"]))

    return max(walk(tree["tree_structure"]) for tree in booster.dump_model()["tree_info"])


def _splits(booster):
    return sum(tree["num_leaves"] - 1 for tree in booster.dump_model()["tree_info"])


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, message):
        self.lines.append(message)

    warning = info


def _assert_repaired(booster, log, X_test, y_test, rounds, limit=10.0):
    assert booster.num_trees() == rounds
    assert _splits(booster) > 0
    assert _auc(booster.predict(X_test), y_test) > 0.65
    # the automatic limit is 1 / learning_rate, applied to the raw leaf output, which shrinkage then scales
    assert _largest_leaf(booster) <= limit * 0.1 * (1 + 1e-9)
    assert log.count("grown without the term") == 1
    assert "quant_mode=none" not in log


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("share", "seed"), [(0.001, 100), (0.01, 103)])
def test_fixedpoint_learns_under_very_unequal_class_weights(device, share, seed):
    X, y, X_test, y_test = _data(seed)
    params = _params(device, quant_mode="fixedpoint", scale_pos_weight=_weighted(y, share), verbose=1)
    booster, log = _train_logged(params, X, y, rounds=25)
    if _splits(booster) and "grown without the term" not in log:
        pytest.skip("this backend splits here with the ridge")
    _assert_repaired(booster, log, X_test, y_test, 25)
    assert "max_delta_step=10" in log


@pytest.mark.parametrize("device", DEVICES)
def test_is_unbalance_learns(device):
    X, y, X_test, y_test = _data(100)
    rare = np.flatnonzero(y == 1)[10:]
    X, y = np.delete(X, rare, axis=0), np.delete(y, rare)
    booster = _train(_params(device, quant_mode="fixedpoint", is_unbalance=True), X, y)
    assert _splits(booster) > 0


@pytest.mark.parametrize("device", DEVICES)
def test_explicit_max_delta_step_wins(device):
    X, y, _, _ = _data(100)
    params = _params(device, quant_mode="fixedpoint", scale_pos_weight=_weighted(y, 0.001), verbose=1)
    unlimited, log = _train_logged({**params, "max_delta_step": 0.0}, X, y, rounds=25)
    assert "max_delta_step=0" in log
    assert _largest_leaf(unlimited) > 1.0
    tight = _train({**params, "max_delta_step": 2.0}, X, y, rounds=25)
    assert _splits(tight) > 0
    assert _largest_leaf(tight) <= 2.0 * 0.1 * (1 + 1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_step_limit_survives_a_learning_rate_schedule(device):
    X, y, _, _ = _data(100)
    params = _params(device, quant_mode="fixedpoint", scale_pos_weight=_weighted(y, 0.001))
    rates = [0.1] * 5 + [0.05] * 5
    booster = _train(params, X, y, callbacks=[flc.reset_parameter(learning_rate=rates)])
    assert booster.num_trees() == len(rates)
    assert _largest_leaf(booster) <= 1.0 + 1e-9


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("boosting", ["rf", "dart"])
def test_random_forest_and_dart_learn_under_very_unequal_class_weights(device, boosting):
    X, y, X_test, y_test = _data(100)
    extra = {"bagging_freq": 1, "bagging_fraction": 0.8} if boosting == "rf" else {}
    params = _params(device, quant_mode="fixedpoint", scale_pos_weight=_weighted(y, 0.001), boosting=boosting, **extra)
    booster = _train(params, X, y)
    assert _splits(booster) > 0
    assert _auc(booster.predict(X_test), y_test) > 0.65


@pytest.mark.skipif(getenv("TASK", "") != "cuda", reason="needs a CUDA build")
def test_cuda_deterministic_learns_under_very_unequal_class_weights():
    X, y, X_test, y_test = _data(100)
    params = _params("cuda", deterministic=True, scale_pos_weight=_weighted(y, 0.001), verbose=1)
    booster, log = _train_logged(params, X, y, rounds=25)
    _assert_repaired(booster, log, X_test, y_test, 25)


@pytest.mark.parametrize("device", DEVICES)
def test_model_with_a_split_still_stops_where_the_ridge_stops_it(device):
    """Continued training: the model loaded already has a split, so the ridge stays on and nothing is added."""
    X, y, _, _ = _data(100)
    weight = _weighted(y, 0.001)
    first = _train(_params(device, quant_mode="none", scale_pos_weight=weight), X, y, rounds=1)
    assert _splits(first) > 0
    params = _params(device, quant_mode="fixedpoint", scale_pos_weight=weight, verbose=0)
    continued, log = _train_logged(params, X, y, init_model=first)
    assert "quant_mode=none" in log
    assert continued.num_trees() == first.num_trees()
    np.testing.assert_array_equal(continued.predict(X), first.predict(X))


@pytest.mark.parametrize("device", DEVICES)
def test_multiclass_without_a_split_names_the_ridge(device):
    X, y, _, _ = _data(100, rows=2000)
    params = _params(
        device, objective="multiclass", num_class=3, quant_mode="fixedpoint", min_gain_to_split=1e30, verbose=0
    )
    booster, log = _train_logged(params, X, y + (X[:, 2] > 0), rounds=2)
    assert _splits(booster) == 0
    assert "quant_mode=none" in log


def _noise_first(device):
    """One column that decides the label, one independent of it, and a seed whose first tree draws the second."""
    X = np.array([[a, b] for a in (0, 1) for b in (0, 1)] * 500, dtype=np.float64)
    y = X[:, 0].copy()
    for seed in range(40):
        params = _params(
            device,
            quant_mode="none",
            feature_fraction=0.5,
            feature_fraction_seed=seed,
            num_leaves=4,
            min_gain_to_split=50.0,
        )
        if flc.train(params, flc.Dataset(X, label=y, params=params), 1).dump_model()["tree_info"][0]["num_leaves"] == 1:
            return X, y, {**params, "quant_mode": "fixedpoint", "verbose": 1}
    raise AssertionError("no seed draws the noise column first")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("boosting", ["gbdt", "rf"])
def test_retry_draws_the_features_of_the_failed_attempt(device, boosting):
    """The first tree draws only noise, with or without the ridge, so the ridge must stay on."""
    X, y, params = _noise_first(device)
    extra = {"bagging_freq": 1, "bagging_fraction": 0.8} if boosting == "rf" else {}
    booster, log = _train_logged({**params, "boosting": boosting, **extra}, X, y, rounds=10)
    assert "grown without the term" not in log
    assert booster.dump_model()["tree_info"][0]["num_leaves"] == 1
    assert _splits(booster) > 0  # later trees draw the deciding column and split with the ridge


@pytest.mark.parametrize("device", DEVICES)
def test_repaired_model_draws_the_features_of_full_precision(device):
    X, y, _, _ = _data(100)
    params = _params(device, scale_pos_weight=_weighted(y, 0.001), feature_fraction=0.4, verbose=1)

    def used(booster):
        def walk(node):
            if "split_feature" not in node:
                return set()
            return {node["split_feature"]} | walk(node["left_child"]) | walk(node["right_child"])

        return [walk(tree["tree_structure"]) for tree in booster.dump_model()["tree_info"]]

    fixed, log = _train_logged({**params, "quant_mode": "fixedpoint"}, X, y, rounds=6)
    assert "grown without the term" in log
    assert used(fixed) == used(_train({**params, "quant_mode": "none"}, X, y, rounds=6))


@pytest.mark.parametrize("device", DEVICES)
def test_rotating_feature_views_learn_under_very_unequal_class_weights(device):
    X, y, X_test, y_test = _data(100)
    params = _params(device, quant_mode="fixedpoint", scale_pos_weight=_weighted(y, 0.001), verbose=1)
    views = [flc.Dataset(X, label=y, params=params, categorical_feature=[0, 1], free_raw_data=False)]
    views.append(flc.Dataset(X.copy(), label=y, reference=views[0], params=params, free_raw_data=False))
    booster, log = _train_logged(params, X, y, rounds=10, feature_views=[v.construct() for v in views])
    assert booster.num_trees() == 10
    assert _auc(booster.predict(X_test), y_test) > 0.65
    assert log.count("grown without the term") == 1
    assert _largest_leaf(booster) <= 1.0 + 1e-9


cuda_only = pytest.mark.skipif(getenv("TASK", "") != "cuda", reason="needs a CUDA build")


def _fit_ensemble(params, X, y, members, retries=True, **kwargs):
    """An Ensemble and what it logged; retries=False trains no splitless member again."""
    params = dict(params, verbose=1)
    if not retries:
        params["cuda_plan"] = "auto,ridge_retries:0"
    log = _Log()
    previous = flc.basic._LOGGER
    flc.register_logger(log)
    try:
        ensemble = flc.Ensemble(params=params, num_boost_round=5, **members).fit(
            flc.Dataset(X, label=y, params=params, free_raw_data=False).construct(), **kwargs
        )
    finally:
        flc.register_logger(previous)
    return ensemble, "".join(log.lines)


def _mixed_members(y, num_members):
    """Every other member has a class weight under which no split is worth more than the safety term."""
    weights = [_weighted(y, 0.001) if k % 2 == 0 else 1.0 for k in range(num_members)]
    return {"members": flc.Bags(k=num_members, base_seed=5), "overrides": {"scale_pos_weight": weights}}


@cuda_only
@pytest.mark.parametrize(
    ("extra", "fit"),
    [
        ({}, {}),
        ({"feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1}, {}),
        ({"boosting": "dart"}, {}),
        ({}, {"member_rows": [flc.BalancedRUS()] * 4}),
        ({}, {"early_stopping_rounds": 3, "early_stopping_mode": "per_fold"}),
    ],
    ids=["plain", "sampled", "dart", "balanced_rus", "per_fold_early_stopping"],
)
def test_ensemble_trains_splitless_members_again_and_leaves_the_others_alone(extra, fit):
    X, y, X_test, y_test = _data(100)
    params = _params("cuda", quant_mode="fixedpoint", num_leaves=31, **extra)
    folds = (np.arange(len(y)) % 4).astype(np.uint8)
    members = _mixed_members(y, 4)
    kwargs = dict(fold_ids=folds, return_oof=True, oof_raw_score=True, **fit)
    once, _ = _fit_ensemble(params, X, y, members, retries=False, **kwargs)
    again, log = _fit_ensemble(params, X, y, members, **kwargs)

    repaired = [k for k in range(4) if _splits(once.boosters_[k]) == 0]
    assert repaired, "the data no longer gives a member without a split"
    assert "they are grown without the term" in log
    assert "has no split" not in log
    for k in range(4):
        held_out = folds == k
        if k in repaired:
            assert _splits(again.boosters_[k]) > 0
            assert _auc(again.boosters_[k].predict(X_test), y_test) > 0.65
            np.testing.assert_allclose(
                again.oof_predictions_[held_out],
                again.boosters_[k].predict(X[held_out], raw_score=True, num_iteration=again.best_iterations_[k] or -1),
                rtol=0,
                atol=1e-9,
            )
        else:
            assert _trees(again.boosters_[k]) == _trees(once.boosters_[k])
            np.testing.assert_array_equal(again.oof_predictions_[held_out], once.oof_predictions_[held_out])
            np.testing.assert_array_equal(
                again.valid_metrics_[: len(once.valid_metrics_), k], once.valid_metrics_[:, k]
            )


@cuda_only
def test_ensemble_retry_keeps_each_member_s_own_seeds():
    """More members than slots: a retried member is the one that the same parameters grow alone."""
    X, y, _, _ = _data(100)
    params = _params("cuda", quant_mode="fixedpoint", num_leaves=31, feature_fraction=0.8)
    folds = (np.arange(len(y)) % 3).astype(np.uint8)
    weight = _weighted(y, 0.001)

    def member(k):
        return {"scale_pos_weight": weight if k % 2 == 0 else 1.0, "bagging_seed": 5, "feature_fraction_seed": k}

    def fit(members):
        return _fit_ensemble(params, X, y, {"members": members}, fold_ids=folds, member_fold_ids=[0] * len(members))[0]

    group = fit([member(k) for k in range(18)])
    for k in (0, 8, 16):
        alone = fit([member(k)])
        assert _splits(alone.boosters_[0]) > 0
        assert _trees(group.boosters_[k]) == _trees(alone.boosters_[0])
    assert _trees(group.boosters_[0]) != _trees(group.boosters_[8])


@cuda_only
@pytest.mark.parametrize("control", ["balanced", "zero_signal"])
def test_ensemble_without_a_repairable_member_is_unchanged(control):
    X, y, _, _ = _data(100)
    params = _params("cuda", quant_mode="fixedpoint", num_leaves=31)
    if control == "zero_signal":
        X = np.zeros_like(X)
        params["scale_pos_weight"] = _weighted(y, 0.001)
    folds = (np.arange(len(y)) % 3).astype(np.uint8)
    members = {"members": flc.Bags(k=3, base_seed=5)}
    once, _ = _fit_ensemble(params, X, y, members, retries=False, fold_ids=folds, return_oof=True)
    again, log = _fit_ensemble(params, X, y, members, fold_ids=folds, return_oof=True)
    assert "grown without the term" not in log
    assert [_trees(b) for b in again.boosters_] == [_trees(b) for b in once.boosters_]
    np.testing.assert_array_equal(again.oof_predictions_, once.oof_predictions_)


@cuda_only
def test_ensemble_with_mean_early_stopping_warns_instead_of_training_again():
    X, y, _, _ = _data(100)
    params = _params("cuda", quant_mode="fixedpoint", num_leaves=31, scale_pos_weight=_weighted(y, 0.001))
    folds = (np.arange(len(y)) % 3).astype(np.uint8)
    ensemble, log = _fit_ensemble(
        params,
        X,
        y,
        {"members": flc.Bags(k=3, base_seed=5)},
        fold_ids=folds,
        early_stopping_rounds=3,
        early_stopping_mode="mean",
    )
    assert [_splits(b) for b in ensemble.boosters_] == [0, 0, 0]
    assert "3 of 3 ensemble members have no split" in log


@cuda_only
@pytest.mark.parametrize("quant_mode", ["fixedpoint", "none"])
@pytest.mark.parametrize("zero_signal", [True, False])
def test_multiclass_ensemble_member_without_a_split_warns(quant_mode, zero_signal):
    X, y, _, _ = _data(100)
    labels = y + (X[:, 2] > 0)
    if zero_signal:
        X = np.zeros_like(X)
    params = _params("cuda", objective="multiclass", num_class=3, quant_mode=quant_mode, num_leaves=31)
    ensemble, log = _fit_ensemble(params, X, labels, {"members": flc.Bags(k=2, base_seed=5)})
    assert all((_splits(b) == 0) == zero_signal for b in ensemble.boosters_)
    assert log.count("have no split") == (1 if zero_signal and quant_mode == "fixedpoint" else 0)
    assert ("2 of 2 ensemble members have no split" in log) == (zero_signal and quant_mode == "fixedpoint")


@cuda_only
@pytest.mark.parametrize("shards", [{}, {"num_gpu": 2, "gpu_device_id_list": "0,0"}], ids=["one", "two"])
@pytest.mark.parametrize(
    ("pack", "members"),
    [
        (None, [{}, {"min_gain_to_split": UNREACHABLE}]),
        # packing trains the costlier second member first
        ("bucketed", [{"num_leaves": 15}, {"num_leaves": 31, "min_gain_to_split": UNREACHABLE}]),
    ],
    ids=["equal", "bucketed"],
)
def test_multiclass_warning_counts_members_and_names_none(shards, pack, members, capfd):
    X, y, _, _ = _data(100)
    labels = y + (X[:, 2] > 0)
    params = _params("cuda", objective="multiclass", num_class=3, quant_mode="fixedpoint", **shards)
    spec = {"members": members} if pack is None else {"members": members, "pack": pack}
    ensemble, log = _fit_ensemble(params, X, labels, spec)
    assert [_splits(b) > 0 for b in ensemble.boosters_] == [True, False]
    captured = capfd.readouterr()
    log += captured.out + captured.err
    assert log.count("have no split") == 1
    assert "1 of 2 ensemble members have no split" in log
    assert "Ensemble member " not in log


def _trees(booster):
    """The model's trees as text, without the parameters (which name the cuda_plan)."""
    return booster.model_to_string().split("\nparameters:")[0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("boosting", ["gbdt", "rf"])
@pytest.mark.parametrize("extra", [{}, {"extra_trees": True}, {"feature_fraction_bynode": 0.5}])
def test_failed_retry_is_bit_identical_to_one_attempt(device, boosting, extra):
    """cuda_plan ridge_retries:0 makes one attempt per tree: a failed second one must leave no trace."""
    X, y, params = _noise_first(device)
    params = {**params, **extra, "boosting": boosting, "verbose": -1}
    if boosting == "rf":
        params.update(bagging_freq=1, bagging_fraction=0.8)
    retried = _train(params, X, y, rounds=10)
    once = _train({**params, "cuda_plan": "auto,ridge_retries:0"}, X, y, rounds=10)
    assert _splits(retried) > 0
    assert _trees(retried) == _trees(once)


@pytest.mark.parametrize("device", DEVICES)
def test_failed_retry_leaves_the_rounding_residuals(device):
    """The first tree splits in neither attempt; the next ones carry its rounding residuals."""
    X, y, _, _ = _data(100)
    params = _params(device, quant_mode="fixedpoint", boosting="rf", bagging_freq=1, bagging_fraction=0.8)
    schedule = [flc.reset_parameter(min_gain_to_split=[UNREACHABLE] + [0.0] * 4)]
    retried = _train(params, X, y, rounds=5, callbacks=schedule)
    once = _train({**params, "cuda_plan": "auto,ridge_retries:0"}, X, y, rounds=5, callbacks=schedule)
    assert _splits(retried) > 0
    assert _trees(retried) == _trees(once)


def _rare(device):
    X, y, _, _ = _data(100)
    params = _params(
        device,
        quant_mode="fixedpoint",
        scale_pos_weight=_weighted(y, 0.001),
        boosting="rf",
        bagging_freq=1,
        bagging_fraction=0.8,
        verbose=1,
    )
    return X, y, params


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("failed", "repaired"), [(2, True), (3, False)])
def test_only_three_trees_are_tried_without_the_ridge(device, failed, repaired):
    X, y, params = _rare(device)
    schedule = [flc.reset_parameter(min_gain_to_split=[UNREACHABLE] * failed + [0.0] * (6 - failed))]
    booster, log = _train_logged(params, X, y, rounds=6, callbacks=schedule)
    assert (_splits(booster) > 0) == repaired
    assert log.count("No split in 3 trees") == (0 if repaired else 1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("stumps", "repaired"), [(2, True), (3, False)])
def test_rolled_back_model_counts_the_attempts_in_its_trees(device, stumps, repaired):
    X, y, params = _rare(device)
    booster = _train({**params, "min_gain_to_split": UNREACHABLE}, X, y, rounds=4, keep_training_booster=True)
    for _ in range(4 - stumps):
        booster.rollback_one_iter()
    booster.reset_parameter({"min_gain_to_split": 0.0})
    booster.update()
    assert booster.num_trees() == stumps + 1
    assert (_splits(booster) > 0) == repaired


@pytest.mark.parametrize("device", DEVICES)
def test_loaded_model_without_a_split_is_repaired_like_the_live_one(device):
    """A random forest cannot be continued from Python; boosted training keeps the one constant tree."""
    X, y, params = _rare(device)
    params = {
        key: value for key, value in params.items() if key not in ("boosting", "bagging_freq", "bagging_fraction")
    }
    closed = {**params, "min_gain_to_split": UNREACHABLE}

    live = _train(closed, X, y, rounds=1, keep_training_booster=True)
    live.reset_parameter({"min_gain_to_split": 0.0})
    live.update()
    loaded = _train(params, X, y, rounds=1, init_model=_train(closed, X, y, rounds=1))

    # not bit for bit: the rounding residuals and tree counters of the live booster are not saved with a model
    for booster in (live, loaded):
        trees = booster.dump_model()["tree_info"]
        assert len(trees) == 2
        assert trees[0]["num_leaves"] == 1
        assert trees[1]["num_leaves"] > 1


@pytest.mark.parametrize("device", DEVICES)
def test_rollback_to_before_the_repair_puts_the_ridge_back(device):
    X, y, params = _rare(device)
    schedule = [flc.reset_parameter(min_gain_to_split=[UNREACHABLE, 0.0, 0.0])]
    log = _Log()
    previous = flc.basic._LOGGER
    flc.register_logger(log)
    try:
        booster = _train(params, X, y, rounds=3, callbacks=schedule, keep_training_booster=True)
        booster.rollback_one_iter()
        booster.rollback_one_iter()
        booster.update()
    finally:
        flc.register_logger(previous)
    assert "".join(log.lines).count("grown without the term") == 2
    assert booster.num_trees() == 2
    assert _splits(booster) > 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("gain_schedule", [[UNREACHABLE, 0.0], [0.0, UNREACHABLE]])
def test_shuffled_model_keeps_the_ridge_off_after_rollback(device, gain_schedule):
    X, y, params = _rare(device)
    schedule = [flc.reset_parameter(min_gain_to_split=gain_schedule)]
    log = _Log()
    previous = flc.basic._LOGGER
    flc.register_logger(log)
    try:
        booster = _train(params, X, y, rounds=2, callbacks=schedule, keep_training_booster=True)
        booster.shuffle_models(0, 2)
        booster.rollback_one_iter()
        booster.reset_parameter({"min_gain_to_split": 0.0})
        booster.update()
    finally:
        flc.register_logger(previous)
    assert "".join(log.lines).count("grown without the term") == 1
    assert booster.num_trees() == 2
    assert booster.dump_model()["tree_info"][1]["num_leaves"] > 1


@pytest.mark.parametrize("device", DEVICES)
def test_failed_reset_parameter_with_feature_views_is_memory_safe(device):
    """A failing reset_parameter on a repaired model with rotating feature views must not UAF."""
    X, y, params = _rare(device)
    p = {**params, "boosting": "gbdt"}
    ds0 = flc.Dataset(X, y, params=p, free_raw_data=False).construct()
    ds1 = flc.Dataset(X[:, ::-1].copy(), y, reference=ds0, params=p, free_raw_data=False).construct()
    booster = flc.train(p, ds0, num_boost_round=3, feature_views=[ds0, ds1], keep_training_booster=True)
    assert _splits(booster) > 0
    with pytest.raises(flc.basic.FalcataError, match="split_select_weights"):
        booster.reset_parameter({"split_select_weights": [1.0]})
    booster.update()
    assert _splits(booster) > 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("boosting", ["gbdt", "dart"])
def test_discarded_gbdt_and_dart_stumps_count_against_retry_limit(device, boosting):
    """Failed GBDT/DART retries (popped stumps) must count toward the 3-attempt cap and emit the warning."""
    X, y, params = _rare(device)
    p = {**params, "boosting": boosting, "min_gain_to_split": UNREACHABLE, "verbose": 0}
    log = _Log()
    previous = flc.basic._LOGGER
    flc.register_logger(log)
    try:
        booster = _train(p, X, y, rounds=5, keep_training_booster=True)
        # After 3 failed attempts, the 4th round must NOT repair even when min_gain_to_split drops to 0.
        booster.reset_parameter({"min_gain_to_split": 0.0})
        booster.update()
    finally:
        flc.register_logger(previous)
    text = "".join(log.lines)
    assert "only the first 3 trees" in text
    assert _splits(booster) == 0


def test_ridge_retries_uses_booster_config_not_dataset_global_plan():
    """Booster's own cuda_plan ridge_retries must win over the plan used when constructing Dataset."""
    X, y, params = _rare("cpu")
    ds_default = flc.Dataset(X, y, params=params).construct()
    b_zero = flc.train({**params, "cuda_plan": "auto,ridge_retries:0"}, ds_default, num_boost_round=3)
    assert _splits(b_zero) == 0

    ds_zero = flc.Dataset(X, y, params={**params, "cuda_plan": "auto,ridge_retries:0"}).construct()
    b_default = flc.train(params, ds_zero, num_boost_round=3)
    assert _splits(b_default) > 0


@pytest.mark.parametrize("device", DEVICES)
def test_rollback_clears_ridge_off_before_shuffle(device):
    """Rolling back past the repaired tree must clear ridge-off immediately, before shuffle_models observes it."""
    X, y, params = _rare(device)
    p = {**params, "boosting": "rf", "bagging_fraction": 0.8, "bagging_freq": 1}
    schedule = [flc.reset_parameter(min_gain_to_split=[UNREACHABLE, UNREACHABLE, 0.0])]
    booster = _train(p, X, y, rounds=3, callbacks=schedule, keep_training_booster=True)
    assert _splits(booster) > 0
    booster.rollback_one_iter()
    booster.shuffle_models(0, 2)
    assert _splits(booster) == 0
    # After 2 stumps, the 3rd tree still has 1 retry left; after rolling back + shuffling + 1 failed retry
    # (3 attempts exhausted), a 4th tree must keep the ridge on and stay splitless.
    booster.reset_parameter({"min_gain_to_split": UNREACHABLE})
    booster.update()
    booster.reset_parameter({"min_gain_to_split": 0.0})
    booster.update()
    assert _splits(booster) == 0


@pytest.mark.skipif(getenv("TASK", "") != "cuda", reason="needs a CUDA build")
def test_cuda_forest_batched_discard_matches_forest_batched_off():
    """Discarding a stump-first batched CUDA forest group must restore residuals/randoms and match forest_batched:off."""
    X, y, params = _rare("cuda")
    p_base = {
        **params,
        "boosting": "rf",
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "extra_trees": True,
    }
    b_batched = _train({**p_base, "cuda_plan": "auto,forest_batched:on"}, X, y, rounds=4)
    b_seq = _train({**p_base, "cuda_plan": "auto,forest_batched:off"}, X, y, rounds=4)
    assert _splits(b_batched) > 0
    np.testing.assert_array_equal(b_batched.predict(X, raw_score=True), b_seq.predict(X, raw_score=True))


@pytest.mark.skipif(getenv("TASK", "") != "cuda", reason="needs a CUDA build")
def test_cuda_trees_per_gradient_stays_sequential_until_split_or_retries_exhausted():
    """Retry-eligible single-output fixed-point rounds must not enter GrowBatchRounds before a split exists."""
    X, y, _, _ = _data(102)
    p = _params(
        "cuda",
        quant_mode="fixedpoint",
        scale_pos_weight=_weighted(y, 0.01),
        boosting="gbdt",
        bagging_freq=1,
        bagging_fraction=0.8,
        trees_per_gradient=3,
        cuda_plan="auto,quant_ef:off",
    )
    b_no_retry = _train({**p, "cuda_plan": "auto,quant_ef:off,ridge_retries:0"}, X, y, rounds=4)
    assert _splits(b_no_retry) == 0
    schedule = [flc.reset_parameter(min_gain_to_split=[UNREACHABLE, 0.0, 0.0, 0.0])]
    booster = _train(p, X, y, rounds=4, callbacks=schedule)
    assert _splits(booster) > 0


@pytest.mark.parametrize("device", DEVICES)
def test_multiclass_random_forest_warns_when_splitless(device):
    """A splitless multiclass fixed-point RF must emit the quant_mode=none warning."""
    rng = np.random.default_rng(13)
    X = rng.standard_normal((400, 5))
    y = rng.integers(0, 3, size=400).astype(float)
    p = _params(
        device,
        objective="multiclass",
        num_class=3,
        boosting="rf",
        bagging_fraction=0.8,
        bagging_freq=1,
        quant_mode="fixedpoint",
        min_gain_to_split=UNREACHABLE,
        verbose=0,
    )
    log = _Log()
    previous = flc.basic._LOGGER
    flc.register_logger(log)
    try:
        booster = _train(p, X, y, rounds=3)
    finally:
        flc.register_logger(previous)
    assert _splits(booster) == 0
    assert "quant_mode=none" in "".join(log.lines)
    assert "Stopped training" not in "".join(log.lines)


@pytest.mark.parametrize("device", DEVICES)
def test_cegb_post_prune_retry_preserves_coupled_feature_penalty(device):
    """If a tree is post-pruned back to 1 leaf, CEGB feature history must be restored before retry."""
    n = 2000
    X = np.zeros((n, 1), dtype=np.float64)
    X[n // 2 :, 0] = 1.0
    y = np.zeros(n, dtype=np.float64)
    y[n // 2 :] = 1.0
    p = {
        "objective": "binary",
        "device_type": device,
        "quant_mode": "fixedpoint",
        "num_leaves": 2,
        "min_data_in_leaf": 1,
        "cegb_penalty_feature_coupled": [1000.0],
        "post_prune_gamma": 1200.0,
        "num_threads": 2,
        "verbose": -1,
    }
    b_def = flc.train(p, flc.Dataset(X, label=y, params=p), num_boost_round=1)
    b_zero = flc.train({**p, "cuda_plan": "auto,ridge_retries:0"}, flc.Dataset(X, label=y, params=p), num_boost_round=1)
    assert _splits(b_def) == _splits(b_zero)


@pytest.mark.skipif(getenv("TASK", "") != "cuda", reason="needs a CUDA build")
def test_cuda_rf_rollback_to_empty_restores_ridge_before_batched_growth():
    """Rolling a repaired CUDA RF back to 0 trees must re-enable the ridge even if batched growth resumes."""
    X, y, params = _rare("cuda")
    p = {**params, "boosting": "rf", "bagging_fraction": 0.8, "bagging_freq": 1}
    booster = _train(p, X, y, rounds=2, keep_training_booster=True)
    assert _splits(booster) > 0
    booster.rollback_one_iter()
    booster.rollback_one_iter()
    booster.reset_parameter({"cuda_plan": "auto,ridge_retries:0"})
    booster.update()
    assert _splits(booster) == 0


def test_unweighted_l2_regression_does_not_emit_false_ridge_warning():
    """Unweighted unbagged L2 regression has no fixed-point ridge and must not warn about class weights."""
    rng = np.random.default_rng(7)
    X = rng.standard_normal((300, 4))
    y = rng.standard_normal(300)
    p = _params("cpu", objective="regression", quant_mode="fixedpoint", verbose=0)
    ds = flc.Dataset(X, label=y, params=p)
    b = flc.train(p, ds, num_boost_round=1, keep_training_booster=True)
    log = _Log()
    previous = flc.basic._LOGGER
    flc.register_logger(log)
    try:
        b.reset_parameter({"min_gain_to_split": UNREACHABLE})
        b.update()
    finally:
        flc.register_logger(previous)
    assert "unequal class weights" not in "".join(log.lines)


@pytest.mark.skipif(getenv("TASK", "") != "cuda", reason="needs a CUDA build")
def test_cuda_ensemble_unweighted_regression_does_not_warn_about_class_weight_ridge():
    """Unweighted constant-Hessian L2 regression members get no ridge and must not warn about unequal class weights."""
    rng = np.random.default_rng(5)
    X = rng.standard_normal((300, 4)).astype(np.float32)
    y = rng.standard_normal(300).astype(np.float32)
    log = _Log()
    previous = flc.basic._LOGGER
    flc.register_logger(log)
    try:
        flc.Ensemble(
            {
                "objective": "regression",
                "device_type": "cuda",
                "quant_mode": "fixedpoint",
                "min_gain_to_split": UNREACHABLE,
                "verbose": 0,
            },
            members=[{"num_leaves": 7}],
            num_boost_round=3,
        ).fit(X, y)
    finally:
        flc.register_logger(previous)
    assert "unequal class weights" not in "".join(log.lines)
