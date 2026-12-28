# coding: utf-8
"""oob_early_stopping_window: stop on the loss of the rows bagging leaves out, per target.

The reference below knows nothing of the implementation: it draws the bags itself, takes the scores before and after
every tree from a model trained without the parameter, and applies the rule to losses written out in NumPy.
"""

import copy
import os
import pickle
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse

import falcata as flc

DEVICE = "cuda" if os.getenv("TASK", "") == "cuda" else "cpu"
MULTI_TARGET = ("multi_regression", "multi_label")


def _params(objective="regression", **kwargs):
    params = {
        "objective": objective,
        "device_type": DEVICE,
        "verbosity": -1,
        "learning_rate": 0.2,
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "bagging_freq": 1,
        "bagging_fraction": 0.7,
        "bagging_seed": 11,
        "num_threads": 4,
        "deterministic": True,
        "force_row_wise": True,
    }
    params.update(kwargs)
    return params


# --------------------------------------------------------------------------- reference


def _philox_uniform(ids, iteration, seed):
    """First word of Philox4x32-10 with counter (id, iteration, 0, 0), as a float32 in [0, 1)."""
    mask = np.uint64(0xFFFFFFFF)
    ids = np.asarray(ids, dtype=np.uint64)
    c = [ids, np.full_like(ids, iteration), np.zeros_like(ids), np.zeros_like(ids)]
    k0, k1 = seed & 0xFFFFFFFF, 0x9E3779B9
    for _ in range(10):
        p0 = np.uint64(0xD2511F53) * c[0]
        p1 = np.uint64(0xCD9E8D57) * c[2]
        c = [
            (p1 >> np.uint64(32)) ^ c[1] ^ np.uint64(k0),
            p1 & mask,
            (p0 >> np.uint64(32)) ^ c[3] ^ np.uint64(k1),
            p0 & mask,
        ]
        k0, k1 = (k0 + 0x9E3779B9) & 0xFFFFFFFF, (k1 + 0xBB67AE85) & 0xFFFFFFFF
    return ((c[0] >> np.uint64(8)).astype(np.float64) * 2.0**-24).astype(np.float32)


class _HostUniform:
    """The CPU sampler: one linear congruential stream per block of 1024 ids, read on across iterations."""

    def __init__(self, num_ids, seed):
        self.num_ids = num_ids
        self.state = np.array([seed + b for b in range((num_ids + 1023) // 1024)], dtype=np.uint32)

    def draw(self):
        out = np.empty(self.num_ids, dtype=np.float32)
        for block in range(len(self.state)):
            x = int(self.state[block])
            for i in range(block * 1024, min(self.num_ids, (block + 1) * 1024)):
                x = (214013 * x + 2531011) & 0xFFFFFFFF
                out[i] = np.float32((x >> 16) & 0x7FFF) / np.float32(32768.0)
            self.state[block] = x
        return out


def _left_out(params, num_data, iterations, label=None, group=None):
    """The rows each of the attempted iterations leaves out."""
    by_query = params.get("bagging_by_query", False)
    num_ids = len(group) if by_query else num_data
    host = _HostUniform(num_ids, params["bagging_seed"])
    fraction = np.full(num_ids, np.float32(params["bagging_fraction"]))
    if "pos_bagging_fraction" in params:
        fraction = np.where(label > 0, params["pos_bagging_fraction"], params["neg_bagging_fraction"])
        fraction = fraction.astype(np.float64 if params["device_type"] == "cpu" else np.float32)
    rows = []
    for i in iterations:
        if i % params["bagging_freq"] == 0:
            if params["device_type"] == "cuda":
                u = _philox_uniform(np.arange(num_ids), i, params["bagging_seed"])
            else:
                u = host.draw()
            out = u >= fraction
            if by_query:
                out = np.repeat(out, group)
            current = np.flatnonzero(out)
        rows.append(current)
    return rows


def _softplus(x):
    return np.logaddexp(0.0, x)


def _binary_loss(params, s, y):
    k = params.get("sigmoid", 1.0)
    gamma_pos = params.get("focal_gamma", 0.0)
    gamma_neg = params.get("asl_gamma_neg", 0.0) or gamma_pos
    x = np.where(y > 0, k * s - params.get("binary_pos_margin", 0.0), -k * s)
    p = 1 / (1 + np.exp(-x))
    loss = -((1 - p) ** np.where(y > 0, gamma_pos, gamma_neg)) * np.log(p)
    return loss * np.where(y > 0, params.get("scale_pos_weight", 1.0), 1.0)


def _huber_loss(d, a):
    return np.where(np.abs(d) <= a, d**2 / 2, a * np.abs(d) - a * a / 2)


def _tweedie_loss(s, y, p):
    return np.exp((2 - p) * s) / (2 - p) - y * np.exp((1 - p) * s) / (1 - p)


def _cross_entropy_lambda_loss(s, y, w):
    z = 1 - np.exp(-w * _softplus(s))
    return -y * np.log(z) - (1 - y) * np.log(1 - z)


_LOSSES = {
    "regression": lambda q, s, y, w: (s - (np.sign(y) * np.sqrt(np.abs(y)) if q.get("reg_sqrt") else y)) ** 2,
    "multi_regression": lambda q, s, y, w: (s - y) ** 2,
    "regression_l1": lambda q, s, y, w: np.abs(s - y),
    "huber": lambda q, s, y, w: _huber_loss(s - y, q["alpha"]),
    "fair": lambda q, s, y, w: q["fair_c"] * np.abs(s - y) - q["fair_c"] ** 2 * np.log(np.abs(s - y) / q["fair_c"] + 1),
    "poisson": lambda q, s, y, w: np.exp(s) - y * s,
    "quantile": lambda q, s, y, w: np.maximum(q["alpha"] * (y - s), (q["alpha"] - 1) * (y - s)),
    "mape": lambda q, s, y, w: np.abs(s - y) / np.maximum(1, np.abs(y)),
    "gamma": lambda q, s, y, w: s + y * np.exp(-s),
    "tweedie": lambda q, s, y, w: _tweedie_loss(s, y, q["tweedie_variance_power"]),
    "negative_binomial": lambda q, s, y, w: (
        (y + q["negbin_dispersion"]) * np.log(q["negbin_dispersion"] + np.exp(s)) - y * s
    ),
    "binary": lambda q, s, y, w: _binary_loss(q, s, y),
    "cross_entropy": lambda q, s, y, w: _softplus(s) - y * s,
    "multi_label": lambda q, s, y, w: _softplus(q["sigmoid"] * s) - y * q["sigmoid"] * s,
    "cross_entropy_lambda": lambda q, s, y, w: _cross_entropy_lambda_loss(s, y, w),
}


def _loss(params, s, y, w):
    """Loss per row, without the sample weight unless the loss is not linear in it."""
    return _LOSSES[params["objective"]](params, s, y, w)


def _reference_stop(params, booster, X, y, window, weight=None, group=None, attempts=None):
    """Per target: the iteration the rule stops at (0: never) and the mean improvements of the windows.

    attempts: per attempted iteration, its index in the model and whether it was added. One in which no target can split
    is dropped: the next one has the same index.
    """
    n = X.shape[0]
    num_iterations = booster.current_iteration()
    if attempts is None:
        attempts = [(i, True) for i in range(num_iterations)]
    rows = _left_out(params, n, [i for i, _ in attempts], label=y if y.ndim == 1 else None, group=group)
    targets = y.reshape(n, -1)
    w = np.ones(n) if weight is None else np.asarray(weight, dtype=np.float64)
    if "pos_bagging_fraction" in params:
        fp, fn = params["pos_bagging_fraction"], params["neg_bagging_fraction"]
        w = w * np.where(y > 0, fp / (1 - fp), fn / (1 - fn))
    steps = np.stack(
        [
            booster.predict(X, raw_score=True, start_iteration=i, num_iteration=1).reshape(n, -1)
            for i in range(num_iterations)
        ]
    )
    scores = np.cumsum(steps, axis=0)
    stops, means, stop_attempts = [], [], []
    for t in range(targets.shape[1]):
        yt = np.float32(targets[:, t]).astype(np.float64)
        improvements = []
        for (i, added), r in zip(attempts, rows, strict=True):
            if not added:
                improvements.append(0.0 if w[r].sum() > 0 else None)
                continue
            # boosting starts from a constant, which the first trees hold: any row's start is the same
            before = scores[i - 1][:, t] if i > 0 else np.full(n, params["_start"][t])
            unit = params["objective"] == "cross_entropy_lambda"
            wl = 1.0 if unit else w[r]
            difference = _loss(params, before[r], yt[r], w[r]) - _loss(params, scores[i][r, t], yt[r], w[r])
            improvements.append((wl * difference).sum() / w[r].sum() if w[r].sum() > 0 else None)
        stop, stop_attempt, target_means = 0, len(attempts), []
        for k in range(window, len(improvements) + 1):
            if improvements[k - 1] is None:
                continue  # a tree that left nothing out counts as 0, and stops nothing
            values = [v or 0.0 for v in improvements[k - window : k]]
            if any(values):  # else no tree of the window has a split: exactly 0, not a matter of rounding
                target_means.append(np.mean(values))
            if not np.mean(values) > 0:
                i, added = attempts[k - 1]
                stop, stop_attempt = i + int(added), k
                break
        stops.append(stop)
        stop_attempts.append(stop_attempt)
        means.append(np.array(target_means))
    grows = np.ptp(steps, axis=1) > 0  # [iteration, target]
    for k, (i, added) in enumerate(attempts):
        trains = np.array(stop_attempts) > k
        if added and i > 0 and trains.any() and not grows[i][trains].any():
            raise _Undecided  # only targets that have stopped could split: dropped with the parameter on, kept without
    return stops, means


class _Undecided(Exception):
    """The reference cannot tell: a window mean is within rounding error of 0, or an iteration is dropped only when the
    stopped targets no longer train (the next one draws another bag, unlike in the model trained without the parameter).
    """


def _start_scores(params, X, y, weight, group, categorical_feature):
    """The constant boosting starts from: 0, or the average that a model which cannot split holds."""
    if not params.get("boost_from_average", True):
        return np.zeros(params.get("num_class", 1))
    p = {k: v for k, v in params.items() if not k.startswith("_")}
    p.update(min_data_in_leaf=X.shape[0], bagging_freq=0, bagging_fraction=1.0, trees_per_gradient=1)
    p.pop("pos_bagging_fraction", None)
    p.pop("neg_bagging_fraction", None)
    p.pop("bagging_by_query", None)
    data = flc.Dataset(X, y, weight=weight, group=group, categorical_feature=categorical_feature)
    booster = flc.train(p, data, num_boost_round=1)
    return booster.predict(X[:1], raw_score=True).reshape(-1)


def _trees(booster):
    text = booster.model_to_string()
    return text[text.index("Tree=0") : text.index("end of trees")] if "Tree=0" in text else ""


def _check_against_reference(
    params, X, y, window, num_boost_round, weight=None, group=None, categorical_feature="auto"
):
    num_data = X.shape[0]
    params = dict(params)
    params["_start"] = _start_scores(params, X, y, weight, group, categorical_feature)
    clean = {k: v for k, v in params.items() if not k.startswith("_")}

    def data(params=None):
        return flc.Dataset(X, y, weight=weight, group=group, categorical_feature=categorical_feature, params=params)

    full = flc.train(clean, data(), num_boost_round=num_boost_round)
    attempts = None
    if full.current_iteration() < num_boost_round:
        stepwise, attempts = flc.Booster(clean, data(clean)), []  # as train() does: the binning depends on them
        for _ in range(num_boost_round):
            iteration = stepwise.current_iteration()
            stepwise.update()
            attempts.append((iteration, stepwise.current_iteration() > iteration))
        assert _trees(stepwise) == _trees(full)
    expected, means = _reference_stop(params, full, X, y, window, weight=weight, group=group, attempts=attempts)
    stopped = flc.train({**clean, "oob_early_stopping_window": window}, data(), num_boost_round=num_boost_round)
    if not all((np.abs(m) > 1e-9 * max(1e-3, np.abs(m).max())).all() for m in means if len(m)):
        raise _Undecided
    np.testing.assert_array_equal(stopped.oob_stop_iterations(), expected)
    last = max(expected) if all(e > 0 for e in expected) else full.current_iteration()
    assert stopped.current_iteration() == last
    num_targets = len(expected)
    full_trees, stopped_trees = full.trees_to_dataframe(), stopped.trees_to_dataframe()
    for t, stop in enumerate(expected):
        keep = stop or last
        for frame in (full_trees, stopped_trees):
            frame["iteration"] = frame["tree_index"] // num_targets
        of_target = [
            f[(f["tree_index"] % num_targets == t) & (f["iteration"] < keep)].reset_index(drop=True)
            for f in (full_trees, stopped_trees)
        ]
        # exact values; one-leaf trees only change the dtype of some columns
        pd.testing.assert_frame_equal(*of_target, check_dtype=False, check_exact=True)
        rest = stopped_trees[(stopped_trees["tree_index"] % num_targets == t) & (stopped_trees["iteration"] >= keep)]
        assert (rest["value"] == 0).all()
        assert len(rest) == last - keep
        prediction = stopped.predict(X, raw_score=True).reshape(num_data, -1)[:, t]
        reference = full.predict(X, raw_score=True, num_iteration=keep).reshape(num_data, -1)[:, t]
        np.testing.assert_array_equal(prediction, reference)
    return stopped, expected


# --------------------------------------------------------------------------- data


def _data(objective, n=1500, num_features=5, num_targets=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, num_features))
    signal = X[:, 0] + 0.5 * X[:, 1] * X[:, 2]
    if objective in ("poisson", "negative_binomial", "tweedie"):
        y = rng.poisson(np.exp(0.4 * signal)).astype(np.float64)
    elif objective == "gamma":
        y = rng.gamma(2.0, np.exp(0.3 * signal)) + 1e-3
    elif objective == "binary":
        y = (signal + rng.logistic(size=n) > 0.5).astype(np.float64)
    elif objective in ("cross_entropy", "cross_entropy_lambda"):
        y = 1 / (1 + np.exp(-signal - rng.normal(size=n)))
    elif objective in MULTI_TARGET:
        noise = rng.normal(size=(n, num_targets))
        strength = np.linspace(0.0, 2.0, num_targets)
        y = signal[:, None] * strength + noise
        if objective == "multi_label":
            y = (y > 0).astype(np.float64)
    else:
        y = signal + rng.normal(size=n)
    return X, y


OBJECTIVES = [
    ("regression", {}),
    ("regression", {"reg_sqrt": True}),
    ("regression_l1", {}),
    ("huber", {"alpha": 0.7}),
    ("fair", {"fair_c": 0.8}),
    ("poisson", {}),
    ("quantile", {"alpha": 0.3}),
    ("mape", {}),
    ("gamma", {}),
    ("tweedie", {"tweedie_variance_power": 1.3}),
    ("negative_binomial", {"negbin_dispersion": 2.0, "negbin_estimate_dispersion": False}),
    ("binary", {}),
    ("binary", {"sigmoid": 1.7, "scale_pos_weight": 2.0}),
    ("binary", {"focal_gamma": 2.0, "asl_gamma_neg": 1.0, "binary_pos_margin": 0.3}),
    ("cross_entropy", {}),
    ("cross_entropy_lambda", {}),
    ("multi_regression", {"num_class": 3}),
    ("multi_label", {"num_class": 3, "sigmoid": 1.4}),
]


# --------------------------------------------------------------------------- tests


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize(("objective", "extra"), OBJECTIVES)
def test_stops_where_the_rule_says(objective, extra, weighted):
    X, y = _data(objective)
    weight = np.random.default_rng(5).uniform(0.2, 3.0, size=len(X)).astype(np.float32) if weighted else None
    stopped, expected = _check_against_reference(
        _params(objective, **extra), X, y, window=5, num_boost_round=80, weight=weight
    )
    assert any(e > 0 for e in expected), "the case never stops: it tests nothing"


@pytest.mark.parametrize("objective", ["regression", "multi_regression"])
@pytest.mark.parametrize(
    "extra",
    [
        {"bagging_freq": 3},
        {"bagging_freq": 7, "bagging_fraction": 0.4},
        {"bagging_fraction": 0.3},
        {"use_quantized_grad": True},
        {"extra_trees": True},
        {"max_bin": 15, "num_leaves": 31},
        {"boost_from_average": False},
        {"linear_tree": True},
    ],
)
def test_bagging_and_tree_settings(objective, extra):
    if "linear_tree" in extra and objective == "multi_regression" and DEVICE == "cuda":
        pytest.skip("covered by the single-output case")
    X, y = _data(objective)
    params = _params(objective, **extra)
    if objective == "multi_regression":
        params["num_class"] = 3
        if "extra_trees" in extra or "use_quantized_grad" in extra:
            pytest.skip("the trees of one target depend on the random numbers the others draw")
    _, expected = _check_against_reference(params, X, y, window=4, num_boost_round=60)
    assert any(e > 0 for e in expected)


def test_query_bagging():
    X, y = _data("regression")
    group = np.full(150, 10)
    params = _params(bagging_by_query=True, bagging_fraction=0.6)
    _, expected = _check_against_reference(params, X, y, window=5, num_boost_round=60, group=group)
    assert expected[0] > 0


def test_class_wise_bagging_weighs_left_out_rows_as_the_bag():
    X, y = _data("binary", n=4000)
    params = _params("binary", pos_bagging_fraction=0.8, neg_bagging_fraction=0.3)
    _, expected = _check_against_reference(params, X, y, window=5, num_boost_round=80)
    assert expected[0] > 0


def test_zero_weight_rows_do_not_count():
    X, y = _data("regression")
    weight = np.ones(len(X), dtype=np.float32)
    weight[::3] = 0.0
    y = y.copy()
    y[::3] = 1e6
    _, expected = _check_against_reference(_params(), X, y, window=5, num_boost_round=60, weight=weight)
    assert expected[0] > 0


def test_targets_equal_single_target_models():
    X, y = _data("multi_regression", num_targets=5)
    params = _params("multi_regression", num_class=5, oob_early_stopping_window=6)
    multi = flc.train(params, flc.Dataset(X, y), num_boost_round=100)
    stops = multi.oob_stop_iterations()
    assert (stops > 0).all()
    assert len(set(stops)) > 1
    assert multi.current_iteration() == stops.max()
    prediction = multi.predict(X)
    for t in range(5):
        params = _params(oob_early_stopping_window=6)
        single = flc.train(params, flc.Dataset(X, y[:, t]), num_boost_round=100)
        assert single.current_iteration() == stops[t]
        np.testing.assert_allclose(single.predict(X), prediction[:, t], rtol=1e-12, atol=1e-12)


def test_window_off_changes_nothing():
    X, y = _data("regression")
    plain = flc.train(_params(), flc.Dataset(X, y), num_boost_round=20)
    off = flc.train(_params(oob_early_stopping_window=0), flc.Dataset(X, y), num_boost_round=20)
    assert plain.model_to_string() == off.model_to_string()
    assert "oob_early_stopping_window" not in off.model_to_string()
    assert len(off.oob_stop_iterations()) == 0
    # a window that never fills measures, and must not disturb the trees
    on = flc.train(_params(oob_early_stopping_window=1000), flc.Dataset(X, y), num_boost_round=20)
    assert _trees(on) == _trees(plain)
    assert "[oob_early_stopping_window: 1000]" in on.model_to_string()


def test_a_target_without_signal_stops_with_an_exact_zero_mean():
    X, y = _data("multi_regression")
    y[:, 1] = 4.0
    params = _params("multi_regression", num_class=3, oob_early_stopping_window=5)
    booster = flc.train(params, flc.Dataset(X, y), num_boost_round=60)
    assert booster.oob_stop_iterations()[1] == 5
    np.testing.assert_allclose(booster.predict(X)[:, 1], 4.0)


@pytest.mark.parametrize("trees_per_gradient", [3, 8])
@pytest.mark.parametrize("objective", ["regression", "multi_regression"])
def test_trees_per_gradient(objective, trees_per_gradient):
    X, y = _data(objective)
    params = _params(objective, trees_per_gradient=trees_per_gradient)
    if objective == "multi_regression":
        params["num_class"] = 3
    _, expected = _check_against_reference(params, X, y, window=5, num_boost_round=80)
    assert any(e > 0 for e in expected)


def test_switching_the_window_on_keeps_the_gradient_batch():
    X, y = _data("regression")
    boosters = []
    for window in (0, 100):
        booster = flc.Booster(_params(trees_per_gradient=4), flc.Dataset(X, y))
        booster.update()
        booster.reset_parameter({"oob_early_stopping_window": window})
        for _ in range(7):
            booster.update()
        boosters.append(booster)
    assert _trees(boosters[0]) == _trees(boosters[1])


def test_save_load_copy_and_continue(tmp_path):
    X, y = _data("multi_regression")
    params = _params("multi_regression", num_class=3, oob_early_stopping_window=5)
    booster = flc.train(params, flc.Dataset(X, y, free_raw_data=False), num_boost_round=80, keep_training_booster=True)
    stops = booster.oob_stop_iterations()
    assert (stops > 0).all()
    prediction = booster.predict(X)
    path = tmp_path / "model.txt"
    booster.save_model(path)
    for other in (
        flc.Booster(model_file=path),
        flc.Booster(model_str=booster.model_to_string()),
        pickle.loads(pickle.dumps(booster)),
        copy.deepcopy(booster),
    ):
        np.testing.assert_array_equal(other.predict(X), prediction)
        assert other.current_iteration() == stops.max()
        assert other.params["oob_early_stopping_window"] == 5
        assert len(other.oob_stop_iterations()) in (0, 3)
    # training has ended: updates add nothing
    assert booster.update()
    assert booster.current_iteration() == stops.max()
    np.testing.assert_array_equal(booster.predict(X), prediction)
    # training on from the saved model starts the rule anew
    more = flc.train(params, flc.Dataset(X, y), num_boost_round=40, init_model=str(path))
    assert more.current_iteration() >= stops.max() + 5
    assert (more.oob_stop_iterations() >= stops.max() + 5).all()
    # refit keeps the shape of the model
    refitted = flc.Booster(model_file=path).refit(X, y)
    assert refitted.num_trees() == booster.num_trees()


def test_rollback_and_parameter_reset():
    X, y = _data("regression")
    train_set = flc.Dataset(X, y, params=_params(), free_raw_data=False)
    params = _params(oob_early_stopping_window=5)
    booster = flc.Booster(params, train_set)
    while not booster.update():
        pass
    stop = booster.current_iteration()
    model = _trees(booster)
    assert booster.oob_stop_iterations()[0] == stop
    booster.rollback_one_iter()
    assert booster.oob_stop_iterations()[0] == 0
    assert booster.current_iteration() == stop - 1
    if DEVICE == "cuda":  # the CPU sampler's streams do not roll back
        assert not booster.update()
        assert booster.oob_stop_iterations()[0] == stop
        assert booster.update()
        assert booster.current_iteration() == stop
        assert len(_trees(booster)) == pytest.approx(len(model), rel=0.05)
    # a learning rate schedule leaves the rule alone
    booster = flc.Booster(params, train_set)
    for _ in range(stop):
        booster.reset_parameter({"learning_rate": 0.2})
        booster.update()
    assert booster.oob_stop_iterations()[0] == stop
    # switching the window off trains on
    booster.reset_parameter({"oob_early_stopping_window": 0})
    assert not booster.update()
    assert booster.current_iteration() == stop + 1
    # and on again starts anew
    booster.reset_parameter({"oob_early_stopping_window": 3})
    for _ in range(3):
        booster.update()
    assert booster.oob_stop_iterations()[0] in (0, stop + 4)


@pytest.mark.parametrize("window", [1, 5])
@pytest.mark.parametrize("eval_freq", [1, 4])
@pytest.mark.parametrize("python_loop", [False, True])
def test_with_ordinary_early_stopping(window, eval_freq, python_loop):
    X, y = _data("regression", n=2000)
    X_valid, y_valid = _data("regression", n=500, seed=1)
    params = _params(metric="l2", oob_early_stopping_window=window)
    reference = flc.train(params, flc.Dataset(X, y), num_boost_round=80)
    stop = reference.current_iteration()
    assert 0 < stop < 80

    def run(rounds, record=None):
        train_set = flc.Dataset(X, y)
        callbacks = [flc.early_stopping(rounds, verbose=False)] if rounds else []
        if record is not None:
            callbacks.append(flc.record_evaluation(record))
        if python_loop:
            callbacks.append(lambda env: None)
        return flc.train(
            params,
            train_set,
            num_boost_round=80,
            valid_sets=[flc.Dataset(X_valid, y_valid, reference=train_set)],
            callbacks=callbacks,
            eval_freq=eval_freq,
            keep_training_booster=True,
        )

    # patience never runs out: the window ends training and the best evaluated iteration is reported
    record = {}
    booster = run(1000, record)
    assert booster.current_iteration() == stop
    evaluated = sorted(set(range(eval_freq, stop + 1, eval_freq)) | {stop})
    curve = [np.mean((booster.predict(X_valid, num_iteration=i) - y_valid) ** 2) for i in evaluated]
    recorded = [v for v in record["valid_0"]["l2"] if v is not None]
    np.testing.assert_allclose(recorded, curve, rtol=1e-6)
    assert booster.best_iteration == evaluated[int(np.argmin(curve))]
    # without early stopping the last iteration is evaluated
    booster = run(0)
    assert booster.current_iteration() == stop
    np.testing.assert_allclose(booster.best_score["valid_0"]["l2"], curve[-1], rtol=1e-6)


def test_cv():
    X, y = _data("regression", n=1200)
    params = _params(metric="l2")
    rounds = 80
    folds = list(
        flc.cv(
            {**params, "oob_early_stopping_window": 5}, flc.Dataset(X, y), rounds, nfold=3, stratified=False
        ).values()
    )[0]
    result = flc.cv(
        {**params, "oob_early_stopping_window": 5},
        flc.Dataset(X, y),
        rounds,
        nfold=3,
        stratified=False,
        return_cvbooster=True,
    )
    boosters = result["cvbooster"].boosters
    stops = [b.current_iteration() for b in boosters]
    assert all(b.oob_stop_iterations()[0] == s for b, s in zip(boosters, stops, strict=True))
    assert len(folds) == max(stops) < rounds
    with_callback = flc.cv(
        {**params, "oob_early_stopping_window": 5},
        flc.Dataset(X, y),
        rounds,
        nfold=3,
        stratified=False,
        callbacks=[lambda env: None],
    )
    np.testing.assert_allclose(list(with_callback.values())[0], folds)
    no_metric = flc.cv(
        {**params, "metric": "None", "oob_early_stopping_window": 5},
        flc.Dataset(X, y),
        rounds,
        nfold=3,
        stratified=False,
        return_cvbooster=True,
    )
    assert [b.current_iteration() for b in no_metric["cvbooster"].boosters] == stops


def test_sklearn_estimator():
    X, y = _data("regression")
    params = _params(oob_early_stopping_window=5)
    params.pop("objective")
    model = flc.FalcataRegressor(n_estimators=80, **params).fit(X, y)
    booster = flc.train(_params(oob_early_stopping_window=5), flc.Dataset(X, y), num_boost_round=80)
    assert model.booster_.current_iteration() == booster.current_iteration() < 80
    np.testing.assert_allclose(model.predict(X), booster.predict(X))


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"bagging_freq": 0}, "needs rows left out"),
        ({"bagging_fraction": 1.0}, "needs rows left out"),
        ({"boosting": "dart"}, "boosting=dart"),
        ({"boosting": "rf"}, "boosting=rf"),
        ({"data_sample_strategy": "goss"}, "data_sample_strategy=goss"),
        ({"data_sample_strategy": "mvs"}, "data_sample_strategy=mvs"),
        ({"nesterov": True}, "nesterov"),
        ({"model_shrink_rate": 0.01}, "model_shrink_rate"),
        ({"objective": "binary", "pos_bagging_fraction": 0.5}, "both classes"),
        ({"objective": "multiclass", "num_class": 3}, "objective=multiclass"),
        ({"objective": "multiclassova", "num_class": 3}, "objective=multiclassova"),
        ({"objective": "lambdarank"}, "objective=lambdarank"),
        ({"objective": "multi_regression", "num_class": 3, "tree_mode": "vector_leaf"}, "vector_leaf"),
        ({"objective": lambda preds, data: (preds, np.ones_like(preds))}, "custom objective"),
        ({"oob_early_stopping_window": -1}, "oob_early_stopping_window"),
    ],
)
def test_refusals(extra, message):
    params = _params(**{"oob_early_stopping_window": 5, **extra})
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 3))
    y = rng.integers(0, params.get("num_class", 2), size=600).astype(np.float64)
    group = None
    if params["objective"] == "multi_regression":
        y = rng.normal(size=(600, 3))
    if params["objective"] == "lambdarank":
        group = np.full(60, 10)
    with pytest.raises(flc.basic.FalcataError, match=message):
        flc.train(params, flc.Dataset(X, y, group=group), num_boost_round=3)


def _stopped_booster(params, X, y, weight=None):
    booster = flc.Booster(params, flc.Dataset(X, y, weight=weight, free_raw_data=False))
    while not booster.oob_stop_iterations().all():
        booster.update()
    assert booster.update()  # adds nothing
    return booster


def test_feature_views_do_not_replace_the_weights():
    X, y = _data("regression")
    weight = np.random.default_rng(2).uniform(0.01, 5.0, size=len(X)).astype(np.float32)
    params = _params(oob_early_stopping_window=3)
    stops = []
    for with_view in (False, True):
        train_set = flc.Dataset(X, y, weight=weight, free_raw_data=False)
        booster = flc.Booster(params, train_set)
        if with_view:
            view = flc.Dataset(X, y, reference=train_set, free_raw_data=False).construct()
            booster.set_feature_views([view])
        for _ in range(60):
            booster.update()
        stops.append(booster.oob_stop_iterations()[0])
    assert stops[0] == stops[1] > 0


def test_a_first_iteration_without_a_split_counts():
    X = np.arange(100, dtype=np.float64).reshape(-1, 1)
    y = np.full(100, 2.0)
    for objective, label in (("regression", y), ("multi_regression", np.column_stack([y, y]))):
        params = _params(objective, oob_early_stopping_window=1)
        if objective == "multi_regression":
            params["num_class"] = 2
        booster = flc.Booster(params, flc.Dataset(X, label))
        booster.update()
        assert booster.current_iteration() == 1
        assert (booster.oob_stop_iterations() == 1).all()


def test_new_labels_or_another_loss_start_the_rule_anew():
    X, y = _data("binary")
    params = _params("binary", oob_early_stopping_window=3)
    booster = _stopped_booster(params, X, y)
    booster.reset_parameter({"learning_rate": 0.1, "scale_pos_weight": 1.0})
    assert booster.oob_stop_iterations()[0] > 0  # the same loss
    booster.reset_parameter({"scale_pos_weight": 3.0})
    assert booster.oob_stop_iterations()[0] == 0
    assert not booster.update()
    booster = _stopped_booster(params, X, y)
    booster.train_set.set_label(1 - y)
    stop = booster.current_iteration()
    assert not booster.update()
    assert booster.current_iteration() == stop + 1
    assert booster.oob_stop_iterations()[0] == 0


def test_outputs_of_one_class_are_finished_after_their_constant_tree():
    X, y = _data("multi_label")
    y[:, 1] = 0.0
    params = _params("multi_label", num_class=3, metric="None", oob_early_stopping_window=4)
    booster = flc.train(params, flc.Dataset(X, y), num_boost_round=100)
    stops = booster.oob_stop_iterations()
    assert (stops > 0).all()
    assert booster.current_iteration() == stops.max() < 100
    params = _params("binary", oob_early_stopping_window=4)
    booster = flc.train(params, flc.Dataset(X, np.zeros(len(X))), num_boost_round=20)
    assert booster.current_iteration() == booster.oob_stop_iterations()[0] == 1
    # also when it continues a model, whose trees it cannot add to
    first = flc.train(_params("binary"), flc.Dataset(X, (X[:, 0] > 0) * 1.0), num_boost_round=3)
    booster = flc.train(params, flc.Dataset(X, np.zeros(len(X))), num_boost_round=20, init_model=first)
    assert booster.current_iteration() == booster.oob_stop_iterations()[0] == 3


def test_a_copied_prefix_reports_no_stop_after_its_end():
    X, y = _data("regression")
    boosters = []
    for keep_training_booster in (True, False):
        train_set = flc.Dataset(X, y)
        boosters.append(
            flc.train(
                _params(metric="l2", oob_early_stopping_window=4),
                train_set,
                num_boost_round=100,
                # its loss rises from early on, so the best iteration is an early one
                valid_sets=[flc.Dataset(X[:50], -y[:50], reference=train_set)],
                callbacks=[flc.early_stopping(1000, verbose=False)],
                keep_training_booster=keep_training_booster,
            )
        )
    trained, prefix = boosters
    assert trained.oob_stop_iterations()[0] == trained.current_iteration()
    if prefix.current_iteration() < trained.current_iteration():
        assert prefix.oob_stop_iterations()[0] == 0
    else:
        assert prefix.oob_stop_iterations()[0] == trained.oob_stop_iterations()[0]
    handle = trained._clone_handle(0, 2)
    copied = flc.Booster._from_handle(handle)
    assert copied.current_iteration() == 2
    assert copied.oob_stop_iterations().tolist() == [0]
    everything = flc.Booster._from_handle(trained._clone_handle(0, -1))
    everything.reset_parameter({"verbosity": -1})
    everything.reset_parameter({"oob_early_stopping_window": 4})
    assert everything.oob_stop_iterations()[0] == trained.oob_stop_iterations()[0]
    # switching the window off clears it on a copy without training data too
    copied.reset_parameter({"oob_early_stopping_window": 0})
    assert len(copied.oob_stop_iterations()) == 0


def test_class_wise_bags_refuse_new_labels():
    X, y = _data("binary")
    params = _params("binary", pos_bagging_fraction=0.8, neg_bagging_fraction=0.2, bagging_freq=50)
    params["oob_early_stopping_window"] = 5
    booster = flc.Booster(params, flc.Dataset(X, y, free_raw_data=False))
    booster.update()
    booster.train_set.set_label(1 - y)
    with pytest.raises(flc.basic.FalcataError, match="create a new Booster"):
        booster.update()


def test_class_wise_bagging_switched_on_after_a_new_objective():
    X, y = _data("binary")
    booster = flc.Booster(_params("binary", bagging_freq=0, bagging_fraction=1.0), flc.Dataset(X, y))
    booster.reset_parameter({"objective": "cross_entropy"})
    booster.reset_parameter({"objective": "binary"})
    booster.train_set.set_weight(np.random.default_rng(1).uniform(0.5, 2.0, size=len(X)))
    booster.update()
    booster.reset_parameter(
        {
            "bagging_freq": 1,
            "pos_bagging_fraction": 0.8,
            "neg_bagging_fraction": 0.4,
            "oob_early_stopping_window": 3,
        }
    )
    for _ in range(100):
        booster.update()
    assert 0 < booster.oob_stop_iterations()[0] == booster.current_iteration() < 100


def test_a_rejected_reset_keeps_class_wise_bags():
    X, y = _data("binary")
    params = _params("binary", pos_bagging_fraction=0.8, neg_bagging_fraction=0.2, bagging_freq=50)
    booster = flc.Booster({**params, "oob_early_stopping_window": 50}, flc.Dataset(X, y, free_raw_data=False))
    booster.update()
    with pytest.raises(flc.basic.FalcataError, match="nonexistent"):
        booster.reset_parameter({"sigmoid": 2.0, "forcedsplits_filename": "/nonexistent.json"})
    assert not booster.update()
    booster.reset_parameter({"objective": "cross_entropy"})
    with pytest.raises(flc.basic.FalcataError, match="create a new Booster"):
        booster.update()


def test_shuffling_the_trees_starts_the_rule_anew():
    X, y = _data("regression")
    booster = _stopped_booster(_params(oob_early_stopping_window=3), X, y)
    booster.shuffle_models(start_iteration=booster.current_iteration() - 1)  # one iteration: nothing moves
    assert booster.oob_stop_iterations()[0] > 0
    booster.shuffle_models()
    assert booster.oob_stop_iterations()[0] == 0
    assert not booster.update()


def test_a_rejected_reset_keeps_the_state():
    X, y = _data("regression")
    booster = _stopped_booster(_params(oob_early_stopping_window=3), X, y)
    stop = booster.current_iteration()
    with pytest.raises(flc.basic.FalcataError, match="needs rows left out"):
        booster.reset_parameter({"objective": "regression_l1", "bagging_fraction": 1.0})
    assert booster.oob_stop_iterations()[0] == stop
    assert booster.update()
    assert booster.current_iteration() == stop
    # switching it off together with the objective is one consistent change
    booster.reset_parameter({"objective": "none", "oob_early_stopping_window": 0})
    assert len(booster.oob_stop_iterations()) == 0


def test_clearing_an_absent_row_mult_keeps_the_state():
    X, y = _data("binary")
    booster = _stopped_booster(_params("binary", oob_early_stopping_window=3), X, y)
    stop = booster.current_iteration()
    booster.set_row_mult(None)
    assert booster.update()
    assert booster.current_iteration() == stop


def test_switched_on_by_a_callback():
    X, y = _data("regression")
    record = {}
    train_set = flc.Dataset(X, y)
    booster = flc.train(
        _params(metric="l2"),
        train_set,
        num_boost_round=80,
        valid_sets=[train_set],
        callbacks=[
            flc.reset_parameter(oob_early_stopping_window=lambda i: 0 if i == 0 else 3),
            flc.record_evaluation(record),
        ],
    )
    assert booster.current_iteration() < 80
    assert len(record["training"]["l2"]) == booster.current_iteration()


def test_refusals_on_a_running_booster():
    X, y = _data("regression", n=600)
    train_set = flc.Dataset(X, y, free_raw_data=False)
    booster = flc.Booster(_params(oob_early_stopping_window=5), train_set)
    booster.update()
    with pytest.raises(flc.basic.FalcataError, match="custom objective"):
        booster.update(fobj=lambda preds, data: (preds - y, np.ones_like(preds)))
    with pytest.raises(flc.basic.FalcataError, match="row_mult"):
        booster.set_row_mult(np.ones(len(X), dtype=np.uint8))
    with pytest.raises(flc.basic.FalcataError, match="needs rows left out"):
        booster.reset_parameter({"bagging_fraction": 1.0})
    masked = flc.Booster(_params(), train_set)
    masked.set_row_mult(np.ones(len(X), dtype=np.uint8))
    with pytest.raises(flc.basic.FalcataError, match="row_mult"):
        masked.reset_parameter({"oob_early_stopping_window": 5})


def _separable(n=1500):
    X = np.random.default_rng(0).normal(size=(n, 4))
    return X, (X[:, 0] > 0).astype(np.float64)


@pytest.mark.parametrize(("trees_per_gradient", "bagging_freq"), [(1, 1), (1, 3), (3, 1)])
@pytest.mark.parametrize("objective", ["regression", "binary"])
def test_stops_when_no_split_is_left(objective, trees_per_gradient, bagging_freq):
    X, y = _separable()
    params = _params(objective, bagging_freq=bagging_freq, trees_per_gradient=trees_per_gradient, min_gain_to_split=2.0)
    booster, _ = _check_against_reference(params, X, y, window=10, num_boost_round=300)
    kept = booster.current_iteration()
    assert 1 < kept < 290
    assert booster.oob_stop_iterations().tolist() == [kept]


@pytest.mark.parametrize("train", ["train", "update", "update_many"])
def test_constant_label_stops(train):
    X, _ = _separable()
    params = _params(oob_early_stopping_window=25)
    data = flc.Dataset(X, np.full(len(X), 3.0))
    rounds = 0
    if train == "train":

        def count(env):
            nonlocal rounds
            rounds += 1

        booster = flc.train(params, data, num_boost_round=1000, callbacks=[count])
    else:
        booster = flc.Booster(params, data)
        while not booster.oob_stop_iterations().all() and rounds < 1000:
            if train == "update":
                booster.update()
                rounds += 1
            else:
                rounds += booster._update_many(1000)[0]
    assert rounds == 25
    assert booster.oob_stop_iterations().tolist() == [1]  # the model keeps the constant tree only
    np.testing.assert_allclose(booster.predict(X), 3.0)


def test_last_target_without_a_split_ends_training():
    X, y = _separable()
    noise = 10 * np.random.default_rng(1).normal(size=len(y))
    params = _params(min_gain_to_split=2.0, oob_early_stopping_window=10)
    alone = flc.train(params, flc.Dataset(X, y), num_boost_round=300)
    multi = {**params, "objective": "multi_regression", "num_class": 2}
    booster = flc.train(multi, flc.Dataset(X, np.column_stack([noise, y])), num_boost_round=300)
    first, last = booster.oob_stop_iterations()
    assert 0 < first < last == alone.current_iteration() < 290  # the noise stops first, then nothing can split
    assert booster.current_iteration() == last
    np.testing.assert_array_equal(booster.predict(X)[:, 1], alone.predict(X))


def test_rollback_after_dropped_iterations():
    X, y = _separable()
    booster = flc.Booster(_params(min_gain_to_split=2.0, oob_early_stopping_window=10), flc.Dataset(X, y))
    for _ in range(300):
        booster.update()
    kept = booster.current_iteration()
    assert booster.oob_stop_iterations().tolist() == [kept]
    booster.rollback_one_iter()
    assert booster.oob_stop_iterations().tolist() == [0]
    for _ in range(40):
        booster.update()
    assert booster.oob_stop_iterations().tolist() == [booster.current_iteration()]
    assert booster.current_iteration() >= kept - 1


def _random_case(seed):
    """One configuration and dataset drawn at random, checked against the reference; returns whether anything stopped."""
    rng = np.random.default_rng(seed)
    objective, extra = OBJECTIVES[rng.integers(len(OBJECTIVES))]
    n = int(rng.choice([60, 400, 1023, 1025, 4097, 9000]))
    num_features = int(rng.choice([2, 5, 40]))
    multi_target = objective in MULTI_TARGET
    num_targets = int(rng.choice([2, 3, 9])) if multi_target else 1
    X, y = _data(objective, n=n, num_features=max(3, num_features), num_targets=num_targets, seed=seed)
    params = _params(
        objective,
        **extra,
        learning_rate=float(rng.choice([0.05, 0.3, 1.0])),
        num_leaves=int(rng.choice([2, 7, 40])),
        min_data_in_leaf=int(rng.choice([1, 5, 20])),
        max_bin=int(rng.choice([7, 63, 255])),
        bagging_freq=int(rng.choice([1, 1, 2, 5])),
        bagging_fraction=float(rng.choice([0.3, 0.632, 0.9])),
        bagging_seed=int(rng.integers(1, 10000)),
        boost_from_average=bool(rng.random() < 0.8),
    )
    if multi_target:
        params["num_class"] = num_targets
    else:
        # the trees of one target would depend on the features drawn for the others
        params["feature_fraction"] = float(rng.choice([1.0, 0.6]))
    weight = rng.uniform(0.1, 4.0, size=n).astype(np.float32) if rng.random() < 0.4 else None
    if weight is not None and rng.random() < 0.3 and objective != "cross_entropy_lambda":
        weight[rng.random(n) < 0.2] = 0.0
    group = None
    if not multi_target and rng.random() < 0.15:
        cuts = np.sort(rng.choice(np.arange(1, n), size=n // 12, replace=False))
        group = np.diff(np.concatenate([[0], cuts, [n]]))
        params["bagging_by_query"] = True
    elif objective == "binary" and rng.random() < 0.4:
        params["pos_bagging_fraction"], params["neg_bagging_fraction"] = rng.choice([0.2, 0.5, 0.8], size=2)
    categorical_feature = "auto"
    if rng.random() < 0.3:
        X[:, 1] = rng.integers(0, 12, size=n)
        categorical_feature = [1]
    if rng.random() < 0.3:
        X[rng.random(X.shape) < 0.15] = np.nan
    if rng.random() < 0.3:
        X = X.astype(np.float32)
    if rng.random() < 0.2:
        X[rng.random(X.shape) < 0.8] = 0.0
        X = scipy.sparse.csr_matrix(X)
    window = int(rng.choice([1, 2, 5, 12]))
    _, expected = _check_against_reference(
        params, X, y, window, 40, weight=weight, group=group, categorical_feature=categorical_feature
    )
    return any(e > 0 for e in expected)


@pytest.mark.parametrize("seed", range(16))
def test_random_configurations(seed):
    try:
        _random_case(seed)
    except _Undecided:
        pytest.skip("the reference is undecided")


def test_command_line(tmp_path):
    binary = Path(__file__).absolute().parents[2] / "falcata"
    if not binary.exists():
        pytest.skip("command line program not built")
    X, y = _data("regression")
    np.savetxt(tmp_path / "train.csv", np.column_stack([y, X]), delimiter=",", fmt="%.17g")
    params = _params(oob_early_stopping_window=5)
    arguments = [f"{k}={v}" for k, v in params.items() if k != "verbosity"]
    subprocess.run(
        [str(binary), "task=train", f"data={tmp_path / 'train.csv'}", f"output_model={tmp_path / 'model.txt'}"]
        + ["num_iterations=80", *arguments],
        check=True,
        capture_output=True,
    )
    model = flc.Booster(model_file=tmp_path / "model.txt")
    booster = flc.train(params, flc.Dataset(X, y), num_boost_round=80)
    assert model.current_iteration() == booster.current_iteration() < 80
    np.testing.assert_allclose(model.predict(X), booster.predict(X), rtol=1e-6)
