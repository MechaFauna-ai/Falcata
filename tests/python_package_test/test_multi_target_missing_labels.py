"""Missing (NaN) labels, target_weights, initial scores and 2-D y for the multi-target objectives (#1075).

The expected values come from code paths that never see a missing label (the rows dropped, one target at a time, labels
rescaled) or from numpy, not from the masked code itself.
"""

import os
import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import r2_score

import falcata as flc

DEVICES = ["cpu", "cuda"] if os.environ.get("TASK") == "cuda" else ["cpu"]
OBJECTIVES = ["multi_regression", "multi_label", "multi_quantile"]
ALPHAS = [0.1, 0.5, 0.9]
LEARNING_RATE = 0.2


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def _params(device, objective="multi_regression", num_class=3, **extra):
    params = {
        "objective": objective,
        "device_type": device,
        "tree_mode": "vector_leaf",
        "num_leaves": 8,
        "learning_rate": LEARNING_RATE,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 1e-3,
        "lambda_l2": 0.5,
        "seed": 3,
        "verbosity": -1,
    }
    if objective == "multi_quantile":
        params["quantile_alpha"] = ALPHAS
    else:
        params["num_class"] = num_class
    if device == "cpu":
        params.update(deterministic=True, force_row_wise=True)
    else:
        params["cuda_plan"] = "auto,nonquant_deterministic:on"  # reproducible histograms: many checks are exact
    params.update(extra)
    return params


def _make_data(objective="multi_regression", n=1500, num_class=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 6))
    X[rng.random(n) < 0.1, 4] = np.nan
    signal = X[:, :4] @ rng.standard_normal((4, num_class)) + rng.normal(scale=0.3, size=(n, num_class))
    if objective == "multi_label":
        return X, (signal > 0.3).astype(np.float32)
    Y = (signal + np.arange(1, num_class + 1) * 4.0).astype(np.float32)
    return X, (Y[:, 0] if objective == "multi_quantile" else Y)


def _train(params, X, y, rounds=8, weight=None):
    return flc.train(params, flc.Dataset(X, y, weight=weight, params=params), rounds)


def _mask_labels(Y, seed=1, rates=(0.1, 0.5, 0.8)):
    rng = np.random.default_rng(seed)
    Y = Y.copy()
    for t, rate in enumerate(rates):
        Y[rng.random(len(Y)) < rate, t] = np.nan
    return Y


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_scalar_trees_with_rows_without_any_label_equal_dropped_rows(device, objective, weighted):
    # Scalar trees count such a row like any row of weight 0. Every row twice, once without a label: each bin then holds
    # two rows per labelled one, so that this count changes nothing.
    X, y = _make_data(objective)
    n = len(X)
    X, y = np.concatenate([X, X]), np.concatenate([y, np.full_like(y, np.nan)])
    weight = np.tile(np.random.default_rng(5).uniform(0.5, 2.0, n), 2).astype(np.float32) if weighted else None
    params = _params(device, objective, tree_mode="scalar")

    data = flc.Dataset(X, y, weight=weight, params=params, free_raw_data=False).construct()
    bst = flc.train(params, data, 8)
    dropped = flc.train(params, data.subset(np.arange(n)), 8)
    np.testing.assert_allclose(bst.predict(X, raw_score=True), dropped.predict(X, raw_score=True), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "extra",
    [{}, {"path_smooth": 5.0}, {"min_data_in_leaf": 60}, {"max_depth": 4}, {"sketch_outputs": 2}],
    ids=["default", "path_smooth", "min_data", "max_depth", "sketch"],
)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_vector_leaves_ignore_rows_without_any_label(device, objective, weighted, extra):
    # The leaf limits are the defaults: the row counts of the split search must leave these rows out as well.
    X, y = _make_data(objective, n=3000)
    unlabelled = (X[:, 0] > 0.3) | (np.random.default_rng(9).random(len(X)) < 0.3)
    y[unlabelled] = np.nan
    weight = np.random.default_rng(5).uniform(0.5, 2.0, len(X)).astype(np.float32) if weighted else None
    params = _params(device, objective, num_leaves=31, **extra)
    for name in ("min_data_in_leaf", "min_sum_hessian_in_leaf"):
        if name not in extra:
            del params[name]
    if "path_smooth" in extra and objective == "multi_regression":
        # Without missing labels the leaves are smoothed by estimated row counts, unless target_weights make the learner
        # refit them, as missing labels do. The estimates are off when the rows have weights.
        params["target_weights"] = [1.0, 1.0, 0.999]

    data = flc.Dataset(X, y, weight=weight, params=params, free_raw_data=False).construct()
    bst = flc.train(params, data, 8)
    dropped = flc.train(params, data.subset(np.flatnonzero(~unlabelled)), 8)
    assert bst.dump_model()["tree_info"][0]["num_leaves"] > 4
    np.testing.assert_allclose(bst.predict(X, raw_score=True), dropped.predict(X, raw_score=True), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("objective", ["multi_regression", "multi_label"])
def test_scalar_trees_treat_a_missing_label_as_weight_zero(device, objective):
    X, Y = _make_data(objective)
    masked = _mask_labels(Y)
    bst = _train(_params(device, objective, tree_mode="scalar"), X, masked)
    single = {"multi_regression": "regression", "multi_label": "binary"}[objective]
    params = _params(device, single, 1, tree_mode="scalar")
    for t in range(3):
        expected = _train(params, X, Y[:, t], weight=(~np.isnan(masked[:, t])).astype(np.float32))
        np.testing.assert_allclose(
            bst.predict(X, raw_score=True)[:, t], expected.predict(X, raw_score=True), rtol=1e-4, atol=1e-4
        )


def _gradients(objective, score, Y):
    if objective == "multi_regression":
        g, h = score - Y, np.ones_like(score)
    else:
        p = 1.0 / (1.0 + np.exp(-score))
        g, h = p - Y, p * (1.0 - p)
    missing = np.isnan(Y)
    return np.where(missing, 0.0, g), np.where(missing, 0.0, h)


def _check_leaves(bst, X, Y, objective, lambda_l2, weight=None):
    """Recompute the initial score and every leaf value in numpy from the leaves the rows fall in."""
    n = X.shape[0]
    w = np.ones(n) if weight is None else np.asarray(weight, dtype=np.float64)
    labelled = ~np.isnan(Y)
    init = np.zeros(Y.shape[1])
    for t in range(Y.shape[1]):
        rows = labelled[:, t]
        if rows.any():
            mean = np.average(Y[rows, t].astype(np.float64), weights=w[rows])
            init[t] = np.log(mean / (1.0 - mean)) if objective == "multi_label" else mean
    score = np.tile(init, (n, 1))
    leaves = bst.predict(X, pred_leaf=True).reshape(n, -1)
    for it in range(bst.num_trees()):
        g, h = _gradients(objective, score, Y.astype(np.float64))
        for leaf in np.unique(leaves[:, it]):
            rows = leaves[:, it] == leaf
            G, H = (g[rows] * w[rows, None]).sum(0), (h[rows] * w[rows, None]).sum(0)
            value = np.where(H > 0, -G / np.maximum(H + lambda_l2, 1e-300), 0.0)
            score[rows] += LEARNING_RATE * value
        actual = bst.predict(X, raw_score=True, num_iteration=it + 1)
        np.testing.assert_allclose(actual, score, rtol=2e-4, atol=2e-4, err_msg=f"iteration {it}")


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"target_weights": [1.0, 0.3, 0.0]},
        {"sketch_method": "top_k", "sketch_outputs": 2},
        {"sketch_method": "random_proj", "sketch_outputs": 2, "target_weights": [2.0, 1.0, 0.5]},
        {"sketch_method": "random_sample", "sketch_outputs": 2},
        {"use_quantized_grad": True},
        {"use_quantized_grad": True, "sketch_method": "top_k", "sketch_outputs": 2, "target_weights": [2.0, 1.0, 0.5]},
    ],
    ids=["plain", "target_weights", "top_k", "random_proj_weights", "random_sample", "quantized", "quantized_top_k"],
)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("objective", ["multi_regression", "multi_label"])
def test_vector_leaves_are_newton_steps_over_labelled_rows(device, objective, weighted, extra):
    X, Y = _make_data(objective)
    masked = _mask_labels(Y)
    weight = np.random.default_rng(8).uniform(0.5, 2.0, len(X)).astype(np.float32) if weighted else None
    bst = _train(_params(device, objective, **extra), X, masked, weight=weight)
    assert bst.num_trees() == 8
    _check_leaves(bst, X, masked, objective, 0.5, weight)


@pytest.mark.parametrize("target_weights", [None, [1.0, 0.25, 0.0]])
@pytest.mark.parametrize("objective", ["multi_regression", "multi_label"])
@pytest.mark.parametrize("by_feature", [False, True])
def test_masked_root_split_maximizes_the_documented_gain(device, by_feature, objective, target_weights):
    rng = np.random.default_rng(4)
    X = rng.integers(0, 20, size=(900, 5)).astype(np.float64)
    Y = np.stack([X[:, 0] > 9, X[:, 1] > 4, X[:, 2]], 1) + rng.normal(scale=0.5, size=(900, 3))
    if objective == "multi_label":
        Y = Y > [0.5, 0.5, 9.0]
    Y = _mask_labels(Y.astype(np.float32), rates=(0.6, 0.2, 0.4))
    if by_feature:
        Y[X[:, 3] < 10, 1] = np.nan
    params = _params(device, objective, num_leaves=2)
    if target_weights is not None:
        params["target_weights"] = target_weights
    root = _train(params, X, Y, 1).dump_model()["tree_info"][0]["tree_structure"]

    w = np.ones(3) if target_weights is None else np.asarray(target_weights)
    init = np.nanmean(Y.astype(np.float64), axis=0)
    if objective == "multi_label":
        init = np.log(init / (1.0 - init))
    g, h = _gradients(objective, np.tile(init, (900, 1)), Y)

    def gain(rows):  # every target with its own labelled rows
        return (w * g[rows].sum(0) ** 2 / (h[rows].sum(0) + 0.5)).sum()

    best = max(
        ((gain(X[:, f] <= v) + gain(X[:, f] > v), f, v) for f in range(5) for v in range(19)), key=lambda item: item[0]
    )
    assert (root["split_feature"], np.floor(root["threshold"])) == best[1:]


@pytest.mark.parametrize("sketch", ["none", "top_k", "random_sample", "random_proj"])
def test_target_weights_equal_rescaled_labels(device, sketch):
    """Weight w has the same splits as scaling a target by sqrt(w), but leaves its leaf values alone."""
    X, Y = _make_data(num_class=5)
    scale = np.array([1.0, 2.0, 0.5, 1.0, 0.25], dtype=np.float32)
    extra = {} if sketch == "none" else {"sketch_method": sketch, "sketch_outputs": 3}
    weighted = _train(_params(device, num_class=5, target_weights=list(scale**2), **extra), X, Y)
    rescaled = _train(_params(device, num_class=5, **extra), X, Y * scale)
    np.testing.assert_array_equal(weighted.predict(X, pred_leaf=True), rescaled.predict(X, pred_leaf=True))
    np.testing.assert_allclose(weighted.predict(X), rescaled.predict(X) / scale, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("masked", [False, True])
def test_zero_weight_target_does_not_affect_splits_or_other_targets(device, masked):
    X, Y = _make_data()
    if masked:
        Y = _mask_labels(Y)
    other = Y.copy()
    other[:, 2] = np.random.default_rng(1).normal(scale=50.0, size=len(Y))
    params = _params(device, target_weights=[1.0, 0.5, 0.0])
    a, b = _train(params, X, Y), _train(params, X, other)
    np.testing.assert_array_equal(a.predict(X, pred_leaf=True), b.predict(X, pred_leaf=True))
    np.testing.assert_array_equal(a.predict(X)[:, :2], b.predict(X)[:, :2])


def test_equal_target_weights_change_nothing(device):
    X, Y = _make_data()
    trees = [
        _train(_params(device, **extra), X, Y).model_to_string().split("parameters:")[0]
        for extra in ({}, {"target_weights": [1.0, 1.0, 1.0]})
    ]
    assert trees[0] == trees[1]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"target_weights": [1.0, 2.0]}, "one value per target"),
        ({"target_weights": [1.0, -1.0, 1.0]}, "finite and >= 0"),
        ({"target_weights": [1.0, float("nan"), 1.0]}, "finite and >= 0"),
        ({"target_weights": [0.0, 0.0, 0.0]}, "positive finite sum"),
        ({"target_weights": [1e-100] * 3}, "between 1e-20 and 1e20"),
        ({"target_weights": [1.0, 1.0, 2.0], "tree_mode": "scalar"}, "vector_leaf"),
    ],
)
def test_invalid_target_weights_are_rejected(device, extra, message):
    X, Y = _make_data(n=200)
    with pytest.raises(flc.basic.FalcataError, match=message):
        _train(_params(device, **extra), X, Y, 1)


def test_vector_leaf_starts_from_the_target_means(device):
    X, Y = _make_data()
    params = _params(device, min_gain_to_split=1e12)
    np.testing.assert_allclose(_train(params, X, Y, 1).predict(X[:2]), np.tile(Y.mean(0), (2, 1)), rtol=1e-5)
    _check_leaves(_train(_params(device), X, Y), X, Y, "multi_regression", 0.5)
    off = _train({**params, "boost_from_average": False}, X, Y, 1)
    np.testing.assert_array_equal(off.predict(X[:2]), np.zeros((2, 3)))


@pytest.mark.parametrize("tree_mode", ["vector_leaf", "scalar"])
@pytest.mark.parametrize("objective", ["multi_regression", "multi_label"])
def test_target_without_labels(device, objective, tree_mode):
    X, Y = _make_data(objective)
    Y[:, 1] = np.nan
    raw = _train(_params(device, objective, tree_mode=tree_mode), X, Y).predict(X, raw_score=True)
    np.testing.assert_array_equal(raw[:, 1], 0.0)
    assert np.isfinite(raw).all()
    if tree_mode == "scalar":
        two = _train(_params(device, objective, 2, tree_mode=tree_mode), X, Y[:, [0, 2]]).predict(X, raw_score=True)
        np.testing.assert_allclose(raw[:, [0, 2]], two, rtol=1e-6)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_no_labels_at_all_is_an_error(device, objective):
    X, y = _make_data(objective, n=100)
    with pytest.raises(flc.basic.FalcataError, match="every label is missing"):
        _train(_params(device, objective), X, np.full_like(y, np.nan), 1)


def _expected_metric(objective, raw, y, weight):
    y = y.astype(np.float64)
    if objective == "multi_quantile":
        d = y[:, None] - raw
        a = np.asarray(ALPHAS)
        loss = np.maximum(a * d, (a - 1.0) * d)
    elif objective == "multi_regression":
        loss = (raw - y) ** 2
    else:
        loss = np.logaddexp(0.0, raw) - y * raw
    w = np.broadcast_to(weight[:, None], loss.shape)
    keep = ~np.isnan(loss)
    value = (loss[keep] * w[keep]).sum() / w[keep].sum()
    return np.sqrt(value) if objective == "multi_regression" else value


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("tree_mode", ["vector_leaf", "scalar"])
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_metrics_skip_missing_labels(device, objective, tree_mode, weighted):
    X, y = _make_data(objective)
    if y.ndim == 2:
        masked = _mask_labels(y)
    else:
        masked = np.where(np.random.default_rng(2).random(len(y)) < 0.3, np.nan, y).astype(np.float32)
    weight = np.random.default_rng(3).uniform(0.5, 2.0, len(X)).astype(np.float32) if weighted else None
    params = _params(device, objective, tree_mode=tree_mode)
    w_tr, w_va = (None, None) if weight is None else (weight[:1000], weight[1000:])
    train = flc.Dataset(X[:1000], masked[:1000], weight=w_tr, params=params)
    valid = flc.Dataset(X[1000:], masked[1000:], weight=w_va, reference=train)
    empty = flc.Dataset(X[1000:], np.full_like(masked[1000:], np.nan), reference=train)
    evals = {}
    bst = flc.train(
        params, train, 5, valid_sets=[train, valid, empty], valid_names=["train", "valid", "empty"],
        callbacks=[flc.record_evaluation(evals)],
    )  # fmt: skip
    ones = np.ones(len(X))
    for name, rows in (("train", slice(0, 1000)), ("valid", slice(1000, None))):
        (values,) = evals[name].values()
        expected = _expected_metric(
            objective, bst.predict(X[rows], raw_score=True), masked[rows], (ones if weight is None else weight)[rows]
        )
        np.testing.assert_allclose(values[-1], expected, rtol=1e-5)
    assert np.isnan(next(iter(evals["empty"].values()))[-1])


def test_min_sum_hessian_counts_labelled_pairs(device):
    """With 3 targets of Hessian 1, min_sum_hessian_in_leaf=m asks for 3 m labels in each leaf."""
    X, Y = _make_data()
    masked = _mask_labels(Y, rates=(0.9, 0.9, 0.9))
    bst = _train(_params(device, num_leaves=31, min_sum_hessian_in_leaf=20.0), X, masked, 3)
    labels = (~np.isnan(masked)).sum(1)
    leaves = bst.predict(X, pred_leaf=True).reshape(len(X), -1)
    assert leaves.max() > 0
    for it in range(leaves.shape[1]):
        assert np.bincount(leaves[:, it], weights=labels).min() >= 60 - 1e-3
    # and the limit does not shrink the leaf values of targets with few labels
    _check_leaves(bst, X, masked, "multi_regression", 0.5)


@pytest.mark.parametrize("tree_mode", ["vector_leaf", "scalar"])
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_langevin_noise_skips_missing_labels(device, objective, tree_mode):
    X, Y = _make_data(objective)
    rows = np.random.default_rng(2).random(len(X)) < 0.3
    masked = Y.copy()
    masked[rows] = np.nan
    params = _params(device, objective, tree_mode=tree_mode, langevin=True, diffusion_temperature=1000.0)
    weight = np.random.default_rng(3).uniform(0.5, 2.0, len(X)).astype(np.float32)
    pred = _train(params, X, masked, weight=weight).predict(X)
    np.testing.assert_allclose(pred, _train(params, X, Y, weight=np.where(rows, 0, weight)).predict(X), rtol=1e-6)


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"max_depth": 3},
        {"cuda_plan": "auto,hybrid:off"},
        {"use_quantized_grad": True},
        {"quant_mode": "fixedpoint"},
        {"sketch_method": "top_k", "sketch_outputs": 2},
        {"sketch_method": "random_sample", "sketch_outputs": 2},
        {"sketch_method": "random_proj", "sketch_outputs": 2},
        {"bagging_fraction": 0.4, "bagging_freq": 1},
        {"target_weights": [1.0, 2.0, 0.5]},
    ],
    ids=lambda extra: "-".join(map(str, extra.values())) or "default",
)
@pytest.mark.parametrize("use_views", [False, True])
@pytest.mark.parametrize("objective", ["multi_regression", "multi_label"])
def test_row_counts_are_those_of_rows_with_any_label(device, objective, use_views, extra):
    X, Y = _make_data(objective, n=4000)
    params = _params(device, objective, min_data_in_leaf=250, boost_from_average=False, **extra)

    def num_leaves(labels):
        data = flc.Dataset(X, labels, params=params)
        views = [flc.Dataset(X, None, reference=data, params=params), data] if use_views else None
        return [t["num_leaves"] for t in flc.train(params, data, 4, feature_views=views).dump_model()["tree_info"]]

    # 200 labels of target 0, but every row has one of another target: a leaf may be split
    first_target = Y.copy()
    first_target[200:, 0] = np.nan
    assert min(num_leaves(first_target)) > 1
    # 450 rows with a label, fewer than two leaves need, among 4000
    few_rows = Y.copy()
    few_rows[np.arange(len(Y)) % 80 >= 9] = np.nan
    assert max(num_leaves(few_rows)) == 1


@pytest.mark.parametrize(
    "extra", [{}, {"use_quantized_grad": True}, {"quant_mode": "fixedpoint"}], ids=["plain", "quantized", "fixedpoint"]
)
def test_feature_view_without_labels(device, extra):
    # the labels of the training data decide how many planes the learner of a view has, not those of the view
    X, Y = _make_data()
    full, Y = Y, _mask_labels(Y)
    params = _params(device, **extra)
    preds = []
    for label in (Y, None, full):
        train_set = flc.Dataset(X, Y, params=params)
        view = flc.Dataset(X, label, reference=train_set, params=params)
        preds.append(flc.train(params, train_set, 6, feature_views=[train_set, view]).predict(X))
    np.testing.assert_array_equal(preds[0], preds[1])
    np.testing.assert_array_equal(preds[0], preds[2])


@pytest.mark.parametrize("extra", [{}, {"quant_mode": "fixedpoint"}], ids=["plain", "fixedpoint"])
def test_feature_views_follow_replaced_labels(device, extra):
    X, Y = _make_data()
    masked = _mask_labels(Y)
    same_rows = np.where(np.isnan(masked[:, :1]), np.nan, Y)
    params = _params(device, boost_from_average=False, **extra)

    def booster(labels):
        train_set = flc.Dataset(X, labels, params=params, free_raw_data=False)
        view = flc.Dataset(X, None, reference=train_set, params=params)
        return train_set, flc.Booster(params, train_set).set_feature_views([view, train_set])

    for before, after in ((Y, masked), (same_rows, masked), (masked, same_rows), (masked, Y)):
        train_set, bst = booster(before)
        train_set.set_label(after)
        bst.reset_parameter({"learning_rate": LEARNING_RATE})
        _, expected = booster(after)
        expected.reset_parameter({"learning_rate": LEARNING_RATE})  # changes the bins of quant_mode=fixedpoint
        for _ in range(2):
            bst.update()
            expected.update()
        np.testing.assert_array_equal(bst.predict(X), expected.predict(X))


def test_groups_of_missing_rows_are_not_stale(device):
    # targets 0 and 1 miss the same rows in the first half only
    X, Y = _make_data()
    half = len(X) // 2
    Y[: half // 2, :2] = np.nan
    Y[half:][X[half:, 1] > 0, 0] = np.nan
    first_half = np.arange(half)
    data = flc.Dataset(X, Y, params=_params(device), free_raw_data=False).construct()
    whole = flc.train(_params(device), data, 4).predict(X)
    subset = flc.train(_params(device), data.subset(first_half), 4).predict(X)
    own = flc.Dataset(X[:half], Y[:half], reference=data, params=_params(device), free_raw_data=False)
    np.testing.assert_array_equal(subset, flc.train(_params(device), own, 4).predict(X))
    np.testing.assert_array_equal(whole, flc.train(_params(device), data, 4).predict(X))
    # target_weights choose among the same groups
    first, second = [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]
    bst = flc.Booster(_params(device, target_weights=first, boost_from_average=False), data)
    bst.reset_parameter({"target_weights": second})
    bst.update()
    fresh = flc.Dataset(X, Y, reference=data, params=_params(device))
    expected = flc.train(_params(device, target_weights=second, boost_from_average=False), fresh, 1)
    np.testing.assert_array_equal(bst.predict(X), expected.predict(X))


@pytest.mark.parametrize("target_weights", [[1, 0, 0, 0], [0, 1, 0, 2]])
def test_random_sample_sketch_draws_targets_with_weight(device, target_weights):
    X, Y = _make_data(num_class=4)
    for seed in range(4):
        params = _params(
            device,
            num_class=4,
            sketch_method="random_sample",
            sketch_outputs=2,
            target_weights=target_weights,
            seed=seed,
        )
        bst = _train(params, X, Y, 3)
        assert all(tree["num_leaves"] > 1 for tree in bst.dump_model()["tree_info"])


def test_target_weights_can_be_reset(device):
    X, Y = _make_data()
    first, second = [1.0, 1.0, 1.0], [0.0, 0.0, 5.0]
    bst = flc.Booster(_params(device, target_weights=first), flc.Dataset(X, Y, params=_params(device)))
    bst.update()
    bst.reset_parameter({"target_weights": second})
    bst.update()
    schedule = flc.train(
        _params(device),
        flc.Dataset(X, Y, params=_params(device)),
        2,
        callbacks=[flc.reset_parameter(target_weights=lambda i: [first, second][i])],
    )
    np.testing.assert_array_equal(bst.predict(X), schedule.predict(X))
    assert not np.array_equal(bst.predict(X), _train(_params(device, target_weights=first), X, Y, 2).predict(X))
    with pytest.raises(flc.basic.FalcataError, match="one value per target"):
        bst.reset_parameter({"target_weights": [1.0, 2.0]})


@pytest.mark.parametrize("objective", ["multi_regression", "multi_quantile"])
def test_rebuilt_dataset_keeps_all_labels(objective):
    X, Y = _make_data(objective)
    Y = Y.copy()
    Y[:250] = np.nan
    params = _params("cpu", objective)
    data = flc.Dataset(X, Y, params=params, free_raw_data=False).construct()
    data._update_params({"max_bin": 31}).construct()
    np.testing.assert_array_equal(data.get_field("label_matrix"), Y)


def test_zero_weight_validation_is_not_unlabelled(device):
    X, Y = _make_data("multi_label")
    params = _params(device, "multi_label", metric="multi_binary_logloss")
    train_set = flc.Dataset(X, Y, params=params)
    one_missing = Y.copy()
    one_missing[0, 0] = np.nan
    values = []
    for label in (Y, one_missing):
        record = {}
        valid = flc.Dataset(X, label, weight=np.zeros(len(X)), reference=train_set, params=params)
        flc.train(params, train_set, 1, valid_sets=[valid], callbacks=[flc.record_evaluation(record)])
        values.append(record["valid_0"]["multi_binary_logloss"][0])
    assert values == [0.0, 0.0]


def test_labels_round_trip_through_dataset():
    X, Y = _make_data(n=70)
    masked = _mask_labels(Y)
    data = flc.Dataset(X, masked, free_raw_data=False).construct()
    np.testing.assert_array_equal(data.get_field("label_matrix"), masked)
    rows = np.arange(0, 70, 3)
    np.testing.assert_array_equal(data.subset(rows).construct().get_field("label_matrix"), masked[rows])
    data.set_label(Y)
    np.testing.assert_array_equal(data.get_field("label_matrix"), Y)


def test_binary_dataset_file_keeps_missing_labels(tmp_path):
    X, y = _make_data("multi_quantile")
    y[::3] = np.nan
    params = _params("cpu", "multi_quantile")
    path = str(tmp_path / "data.bin")
    flc.Dataset(X, y, params=params).save_binary(path)
    np.testing.assert_array_equal(
        flc.train(params, flc.Dataset(path), 4).predict(X), _train(params, X, y, 4).predict(X)
    )


def test_replacing_labels_switches_masking(device):
    X, Y = _make_data()
    masked = _mask_labels(Y)
    params = _params(device)
    data = flc.Dataset(X, Y, params=params, free_raw_data=False)
    flc.train(params, data, 2)
    for labels in (masked, Y):
        data.set_label(labels)
        again = flc.train(params, data, 4).predict(X)
        np.testing.assert_array_equal(again, _train(params, X, labels, 4).predict(X))


@pytest.mark.parametrize(
    "extra",
    [{}, {"use_quantized_grad": True}, {"bagging_fraction": 0.6, "bagging_freq": 1}, {"sketch_outputs": 2}],
    ids=["plain", "quantized", "bagging", "auto_sketch"],
)
@pytest.mark.parametrize("tree_mode", ["vector_leaf", "scalar"])
def test_labels_replaced_under_a_live_booster(device, tree_mode, extra):
    X, Y = _make_data()
    masked = _mask_labels(Y)
    same_rows = np.where(np.isnan(masked[:, :1]), np.nan, Y)  # missing in the same rows: one Hessian for all targets
    params = _params(device, tree_mode=tree_mode, boost_from_average=False, **extra)
    for before, after in ((Y, masked), (masked, Y), (same_rows, masked), (masked, same_rows)):
        data = flc.Dataset(X, before, params=params, free_raw_data=False)
        bst = flc.Booster(params, data)
        data.set_label(after)
        bst.reset_parameter({"learning_rate": LEARNING_RATE})
        bst.update()
        np.testing.assert_array_equal(bst.predict(X), _train(params, X, after, 1).predict(X))


def test_random_sample_sketch_skips_unlabelled_targets(device):
    X, Y = _make_data(num_class=20)
    Y[:, 1:] = np.nan
    params = _params(device, num_class=20, sketch_method="random_sample", sketch_outputs=2)
    bst = _train(params, X, Y, 3)
    assert all(tree["num_leaves"] > 1 for tree in bst.dump_model()["tree_info"])


def test_bagging_with_missing_labels(device):
    X, Y = _make_data()
    masked = _mask_labels(Y)
    bst = _train(_params(device, bagging_fraction=0.7, bagging_freq=1, learning_rate=0.1), X, masked, 40)
    pred = bst.predict(X)
    for t in range(3):
        rows = np.isnan(masked[:, t])
        assert np.mean((pred[rows, t] - Y[rows, t]) ** 2) < 0.5 * Y[rows, t].var()


# ---- scikit-learn


def _regressor(device, **extra):
    if device == "cuda":
        extra["cuda_plan"] = "auto,nonquant_deterministic:on"
    return flc.FalcataRegressor(n_estimators=10, device_type=device, verbosity=-1, n_jobs=2, **extra)


@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
def test_regressor_fits_a_label_matrix(device, tree_mode):
    X, Y = _make_data()
    masked = _mask_labels(Y)
    model = _regressor(device, tree_mode=tree_mode).fit(
        X[:1000], masked[:1000], eval_X=(X[1000:], X[:1000]), eval_y=(masked[1000:], masked[:1000])
    )
    assert model.objective_ == "multi_regression"
    pred = model.predict(X)
    assert pred.shape == Y.shape
    assert set(model.evals_result_) == {"valid_0", "valid_1"}
    assert list(model.evals_result_["valid_0"]) == ["multi_rmse"]
    assert model.score(X, Y) == pytest.approx(r2_score(Y, pred))
    rows = ~np.isnan(masked)
    per_target = [r2_score(masked[rows[:, t], t], pred[rows[:, t], t]) for t in range(3)]
    assert model.score(X, masked) == pytest.approx(np.mean(per_target))

    np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict(X), pred)
    fresh = clone(model)
    assert fresh.objective is None
    np.testing.assert_array_equal(fresh.fit(X[:1000], masked[:1000]).predict(X), pred)

    assert model.fit(X, Y[:, 0]).predict(X).shape == (len(X),)
    assert model.objective_ == "regression"


def test_callable_metric_gets_the_label_matrix(device):
    X, Y = _make_data(n=400)
    masked = _mask_labels(Y)
    seen = []

    def metric(y_true, y_pred):
        seen.append(y_true)
        return "mine", float(np.sqrt(np.nanmean((y_true - y_pred) ** 2))), False

    model = _regressor(device).fit(X, masked, eval_X=X, eval_y=masked.copy(), eval_metric=metric)
    np.testing.assert_array_equal(seen[0], masked)
    history = model.evals_result_["valid_0"]
    np.testing.assert_allclose(history["mine"], history["multi_rmse"], rtol=1e-5)
    assert all(labels is seen[0] for labels in seen)  # copied out of the core once, not on every call


def test_cached_label_matrix_follows_new_labels():
    X, Y = _make_data(n=100)
    data = flc.Dataset(X, Y, free_raw_data=False).construct()
    np.testing.assert_array_equal(data._get_label_matrix(), Y)
    data.set_label(Y + 1)
    np.testing.assert_array_equal(data._get_label_matrix(), Y + 1)
    data._update_params({"max_bin": 31}).construct()
    data.set_label(Y)
    np.testing.assert_array_equal(data._get_label_matrix(), Y)


def test_masked_score_keeps_double_precision():
    X, Y = _make_data()
    Y = Y.astype(np.float64)
    reg = flc.FalcataRegressor(n_estimators=2, verbosity=-1, device_type="cpu").fit(X, Y)
    Y += 1e10
    Y[0, 0] = np.nan
    expected = [r2_score(Y[1:, 0], reg.predict(X)[1:, 0])] + [r2_score(Y[:, t], reg.predict(X)[:, t]) for t in (1, 2)]
    assert reg.score(X, Y) == pytest.approx(np.mean(expected), rel=1e-12)


def test_masked_score_skips_targets_without_weight():
    X, Y = _make_data()
    reg = flc.FalcataRegressor(n_estimators=2, verbosity=-1, device_type="cpu").fit(X, Y)
    Y[:750, 0] = np.nan
    weight = (np.arange(len(X)) < 750).astype(float)
    expected = [r2_score(Y[:750, t], reg.predict(X)[:750, t]) for t in (1, 2)]
    assert reg.score(X, Y, sample_weight=weight) == pytest.approx(np.mean(expected))


def test_callable_metric_of_multi_quantile_gets_missing_labels():
    X, y = _make_data("multi_quantile")
    masked = y.copy()
    masked[::3] = np.nan
    seen = []

    def metric(y_true, _):
        seen.append(np.array(y_true))
        return "x", 0.0, False

    params = {"objective": "multi_quantile", "quantile_alpha": ALPHAS, "device_type": "cpu"}
    model = flc.FalcataRegressor(n_estimators=1, verbosity=-1, **params)
    model.fit(X, y, eval_X=(X,), eval_y=(masked,), eval_metric=metric)
    np.testing.assert_array_equal(seen[0], masked)


def test_arrow_label_matrix_from_nullable_columns():
    pa = pytest.importorskip("pyarrow")
    pd = pytest.importorskip("pandas")
    X, _ = _make_data(n=100)
    frame = pd.DataFrame({"a": pd.array([1, None] * 50, dtype="Int32"), "b": pd.array([None, 2.5] * 50, "Float32")})
    data = flc.Dataset(X, pa.Table.from_pandas(frame)).construct()
    np.testing.assert_array_equal(data.get_field("label_matrix"), np.tile([[1, np.nan], [np.nan, 2.5]], (50, 1)))


def test_regressor_label_containers(device):
    pd = pytest.importorskip("pandas")
    X, Y = _make_data(n=400)
    masked = _mask_labels(Y)
    expected = _regressor(device).fit(X, masked).predict(X)
    frame = pd.DataFrame(masked, columns=["a", "b", "c"])
    for y in (frame, frame.astype("Float32"), masked.tolist(), masked.astype(np.float64)):
        np.testing.assert_array_equal(_regressor(device).fit(X, y).predict(X), expected)
    pa = pytest.importorskip("pyarrow")
    table = pa.Table.from_pandas(frame)
    np.testing.assert_array_equal(_regressor(device).fit(X, table).predict(X), expected)


def test_regressor_rejects_bad_label_matrices(device):
    X, Y = _make_data(n=200)
    with pytest.raises(ValueError, match="takes one label per row"):
        _regressor(device, objective="huber").fit(X, Y)
    with pytest.raises(ValueError, match="does not match the 3 columns"):
        _regressor(device, num_class=2).fit(X, Y)
    with pytest.raises(ValueError, match="has 100 rows"):
        _regressor(device).fit(X, Y[:100])
    with pytest.raises(ValueError, match="infinity"):
        _regressor(device).fit(X, np.where(Y > 13, np.inf, Y))
    with pytest.raises(ValueError, match="have 2 columns"):
        _regressor(device).fit(X, Y, eval_X=X, eval_y=Y[:, :2])
    # one label per row: scikit-learn's check still rejects NaN
    with pytest.raises(ValueError, match="NaN"):
        _regressor(device).fit(X, np.where(Y[:, 0] > 5, np.nan, Y[:, 0]))


@pytest.mark.parametrize(
    ("objective", "message"),
    [("era_corr", "requires finite labels"), ("multi_label", r"finite labels in \[0, 1\]")],
    ids=["era_corr", "multi_label"],
)
def test_label_checks_of_other_objectives_still_hold(device, objective, message):
    X, Y = _make_data(n=200)
    params = _params(device, objective, 3 if objective == "multi_label" else 1, tree_mode="scalar")
    y = Y if objective == "multi_label" else Y[:, 0]  # not 0/1
    if objective == "era_corr":
        y = np.where(np.arange(200) % 7 == 0, np.nan, y)
    data = flc.Dataset(X, y, era=np.repeat(np.arange(4), 50) if objective == "era_corr" else None)
    with pytest.raises(flc.basic.FalcataError, match=message):
        flc.train(params, data, 1)


# ---- randomized differential test


def _percentile(values, weights, alpha):
    """Quantile as multi_quantile defines it, with weights the interpolated weighted CDF of LightGBM."""
    if len(values) == 0:
        return 0.0
    if weights is None:
        return np.quantile(values, alpha)
    order = np.argsort(values, kind="stable")
    v, cdf = values[order], np.cumsum(weights[order].astype(np.float64))
    threshold = cdf[-1] * alpha
    pos = min(int(np.searchsorted(cdf, threshold, side="right")), len(v) - 1)
    if pos in {0, len(v) - 1}:
        return v[pos]
    share = (threshold - cdf[pos - 1]) / (cdf[pos] - cdf[pos - 1]) if cdf[pos] - cdf[pos - 1] >= 1.0 else 0.0
    return v[pos - 1] + share * (v[pos] - v[pos - 1])


def _check_quantile_leaves(bst, X, y, weight):
    n = X.shape[0]
    rows = ~np.isnan(y)
    y64 = y.astype(np.float64)
    init = [_percentile(y64[rows], None if weight is None else weight[rows], a) for a in ALPHAS]
    score = np.tile(np.asarray(init), (n, 1))
    leaves = bst.predict(X, pred_leaf=True).reshape(n, -1)
    for it in range(bst.num_trees()):
        residual = y64[:, None] - score
        step = np.zeros_like(score)
        for leaf in np.unique(leaves[:, it]):
            in_leaf = leaves[:, it] == leaf
            used = in_leaf & rows
            for k, alpha in enumerate(ALPHAS):
                step[in_leaf, k] = _percentile(residual[used, k], None if weight is None else weight[used], alpha)
        if bst.num_trees() > 1 or leaves.max() > 0:
            score += LEARNING_RATE * step
        actual = bst.predict(X, raw_score=True, num_iteration=it + 1)
        np.testing.assert_allclose(actual, score, rtol=2e-4, atol=2e-4, err_msg=f"iteration {it}")


# ---- boosting=dart and boosting=rf


DART = {"boosting": "dart", "drop_rate": 0.5, "skip_drop": 0.3}
FOREST = {"boosting": "rf", "feature_fraction": 0.6}
MODES = {
    "dart": DART,
    "dart_xgboost": {**DART, "xgboost_dart_mode": True, "skip_drop": 0.0},
    "dart_uniform": {**DART, "uniform_drop": True, "max_drop": 3},
    "rf": FOREST,
}
BAG = {"bagging_fraction": 0.7, "bagging_freq": 1}


def _step(objective, score, y, weight, leaves, lambda_l2):
    """Output of each row's leaf without shrinkage: a Newton step, or the quantiles of the residuals."""
    y = y.astype(np.float64)
    step = np.zeros_like(score)
    w = np.ones(len(y)) if weight is None else weight.astype(np.float64)
    if objective != "multi_quantile":
        g, h = _gradients(objective, score, y)
    for leaf in np.unique(leaves):
        rows = leaves == leaf
        if objective == "multi_quantile":
            used = rows & ~np.isnan(y)
            for k, alpha in enumerate(ALPHAS):
                step[rows, k] = _percentile(y[used] - score[used, k], None if weight is None else weight[used], alpha)
        else:
            G, H = (g[rows] * w[rows, None]).sum(0), (h[rows] * w[rows, None]).sum(0)
            step[rows] = np.where(H > 0, -G / np.maximum(H + lambda_l2, 1e-300), 0.0)
    return step


def _initial_score(objective, y, weight):
    y = y.astype(np.float64)
    if objective == "multi_quantile":
        rows = ~np.isnan(y)
        return np.array([_percentile(y[rows], None if weight is None else weight[rows], a) for a in ALPHAS])
    w = np.ones(len(y)) if weight is None else weight.astype(np.float64)
    init = np.zeros(y.shape[1])
    for t in range(y.shape[1]):
        rows = ~np.isnan(y[:, t])
        if rows.any():
            mean = np.average(y[rows, t], weights=w[rows])
            init[t] = np.log(mean / (1.0 - mean)) if objective == "multi_label" else mean
    return init


def _raw(booster, X):
    """The scores behind the metrics. For a forest predict(raw_score=True) is the sum of the trees, not their average."""
    raw = booster.predict(X, raw_score=True)
    return raw / booster.num_trees() if booster.params["boosting"] == "rf" else raw


def _check_mode(params, train, X, y, weight, rounds, valid=None):
    """Follow dart or rf round by round: the new tree, the trees that were dropped, and the scores behind the metrics.

    Which trees a dart round dropped is read from the model: their outputs changed.
    """
    objective, forest = params["objective"], params["boosting"] == "rf"
    init = np.tile(_initial_score(objective, y, weight), (len(y), 1))
    booster = flc.Booster(params, train)
    if valid is not None:
        booster.add_valid(valid[0], "valid")
    expected, num_dropped = [], 0
    for it in range(rounds):
        booster.update()
        if booster.num_trees() == it:
            break  # dart adds no tree without a split
        actual = [booster.predict(X, raw_score=True, start_iteration=i, num_iteration=1) for i in range(it + 1)]
        leaves = booster.predict(X, pred_leaf=True, start_iteration=it, num_iteration=1).reshape(-1)
        if forest:
            expected.append(init + _step(objective, init, y, weight, leaves, params["lambda_l2"]))
        else:
            dropped = [i for i in range(it) if not np.allclose(actual[i], expected[i], rtol=1e-3, atol=1e-6)]
            k, lr = len(dropped), LEARNING_RATE
            score = init if (it == 0 or 0 in dropped) else np.zeros_like(init)
            for i in range(it):
                if i not in dropped:
                    score = score + expected[i]
            shrinkage = lr if k == 0 else lr / (k + (lr if params.get("xgboost_dart_mode") else 1.0))
            scale = k / (k + (lr if params.get("xgboost_dart_mode") else 1.0))
            for i in dropped:
                if i == 0:
                    expected[i] = init + (expected[i] - init) * scale
                else:
                    expected[i] = expected[i] * scale
            step = _step(objective, score, y, weight, leaves, params["lambda_l2"])
            if it == 0 and leaves.max() == 0:
                step = np.zeros_like(step)
            expected.append(shrinkage * step + (init if it == 0 else 0.0))
            num_dropped += k
        for i in range(it + 1):
            np.testing.assert_allclose(actual[i], expected[i], rtol=5e-4, atol=5e-4, err_msg=f"round {it}, tree {i}")
        sets = [(booster.eval_train(), X, y, weight)]
        if valid is not None:
            sets.append((booster.eval_valid(), *valid[1:]))
        for result, data, label, w in sets:
            raw = _raw(booster, data)
            metric = _expected_metric(objective, raw, label, np.ones(len(label)) if w is None else w)
            np.testing.assert_allclose(result[0][2], metric, rtol=1e-4, atol=1e-6)
    return booster, num_dropped


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("extra", [{}, {"sketch_outputs": 2}, {"quant_mode": "fixedpoint"}], ids=str)
@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_dart_and_forests_follow_the_reference(device, objective, mode, extra, weighted):
    X, y = _make_data(objective)
    if y.ndim == 2:
        y = _mask_labels(y, rates=(0.1, 0.5, 1.0))  # the last target has no label at all
    else:
        y[np.random.default_rng(2).random(len(y)) < 0.4] = np.nan
    weight = np.random.default_rng(8).uniform(0.5, 2.0, len(X)).astype(np.float32) if weighted else None
    w = (None, None) if weight is None else (weight[:1000], weight[1000:])
    params = _params(device, objective, **MODES[mode], **extra)
    if y.ndim == 2:
        params["target_weights"] = [1.0, 0.25, 2.0]
    train = flc.Dataset(X[:1000], y[:1000], weight=w[0], params=params)
    valid = flc.Dataset(X[1000:], y[1000:], weight=w[1], reference=train)
    booster, dropped = _check_mode(
        params, train, X[:1000], y[:1000], w[0], 8, valid=(valid, X[1000:], y[1000:], w[1])
    )  # fmt: skip
    assert booster.num_trees() == 8
    assert dropped > 0 or mode == "rf"
    if y.ndim == 2:
        np.testing.assert_array_equal(_raw(booster, X)[:, 2], 0.0)
    booster.rollback_one_iter()
    np.testing.assert_allclose(
        booster.eval_valid()[0][2],
        _expected_metric(objective, _raw(booster, X[1000:]), y[1000:], np.ones(500) if w[1] is None else w[1]),
        rtol=1e-4,
    )


@pytest.mark.parametrize("bagging", [{}, BAG], ids=["all_rows", "bagging"])
@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("objective", ["multi_regression", "multi_label"])
def test_dart_and_forests_equal_training_of_the_only_weighted_target(device, objective, mode, bagging):
    """Splits come from one target, so its outputs are those of scalar training with weight 0 for missing labels."""
    X, Y = _make_data(objective, n=6000)
    # three values: a value without a labelled row in the bag gives thresholds of equal gain, and scalar trees count rows
    # of weight 0, so they choose others. Small trees: scalar trees stop searching a feature below a node where it had no
    # gain, which costs them later splits
    X = np.clip(np.round(np.nan_to_num(X)), -1, 1)
    masked = _mask_labels(Y, rates=(0.1, 0.3, 0.5))
    single = {"multi_regression": "regression", "multi_label": "binary"}[objective]
    for t in range(3):
        target_weights = [float(k == t) for k in range(3)]
        extra = {"num_leaves": 5, **MODES[mode], **bagging}
        vector = _train(_params(device, objective, target_weights=target_weights, **extra), X, masked)
        params = _params(device, single, 1, tree_mode="scalar", **extra)
        if single == "binary" and mode == "rf":
            # multi_label vector-leaf forests use 1-step Newton leaves, not single-target Breiman leaves
            params["rf_breiman_leaves"] = False
        scalar = _train(params, X, Y[:, t], weight=(~np.isnan(masked[:, t])).astype(np.float32))
        np.testing.assert_allclose(
            vector.predict(X, raw_score=True)[:, t], scalar.predict(X, raw_score=True), rtol=1e-4, atol=1e-4
        )


@pytest.mark.parametrize("objective", ["multi_regression", "multi_label"])
def test_dart_continues_training_with_missing_labels(device, objective):
    X, Y = _make_data(objective)
    masked = _mask_labels(Y, rates=(0.1, 0.5, 1.0))
    first = _train(_params(device, objective), X, masked, 5)
    base = first.predict(X, raw_score=True)
    params = _params(device, objective, **DART)
    continued = flc.train(params, flc.Dataset(X, masked, params=params), 6, init_model=first)
    offset = flc.train(params, flc.Dataset(X, masked, init_score=base, params=params), 6)
    raw = continued.predict(X, raw_score=True)
    np.testing.assert_allclose(raw, base + offset.predict(X, raw_score=True), rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(raw[:, 2], 0.0)
    ones = np.ones(len(X))
    assert _expected_metric(objective, raw, masked, ones) < _expected_metric(objective, base, masked, ones)


def test_forest_does_not_continue_another_model(device):
    X, Y = _make_data()
    masked = _mask_labels(Y)
    first = _train(_params(device), X, masked, 2)
    params = _params(device, **FOREST)
    with pytest.raises(flc.basic.FalcataError, match="init_score"):
        flc.train(params, flc.Dataset(X, masked, params=params), 2, init_model=first)


@pytest.mark.parametrize("limit", [{}, {"lambda_l1": 0.5}], ids=str)
def test_automatic_sketch_of_a_forest_with_missing_labels_changes_its_targets(device, limit, capfd):
    """top_k would pick the same targets for every tree of a forest, whose gradients never change."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 20))
    Y = (X * (1 + 0.02 * np.arange(20))).astype(np.float32)  # target k depends on feature k alone
    Y[rng.random(Y.shape) < 0.3] = np.nan
    params = {**_params(device, num_class=20, sketch_outputs=4, **FOREST, **limit), "num_leaves": 31, "verbosity": 1}
    booster = _train(params, X, Y, 60)
    captured = capfd.readouterr()
    assert "sketch_method=auto uses random_sample" in captured.out + captured.err
    assert np.count_nonzero(booster.feature_importance("split") >= 10) >= 18
    chosen = _train({**params, "sketch_method": "random_sample"}, X, Y, 60)
    np.testing.assert_array_equal(booster.predict(X), chosen.predict(X))


def _fuzz_case(seed, device):
    """Train one random configuration with missing labels and check it against the references above."""
    rng = np.random.default_rng(seed)
    objective = str(rng.choice(["multi_regression", "multi_label", "multi_quantile"], p=[0.45, 0.4, 0.15]))
    n = int(rng.choice([60, 300, 1100, 4000]))
    num_features = int(rng.integers(2, 13))
    num_class = 3 if objective == "multi_quantile" else int(rng.choice([2, 3, 5, 16, 20]))
    X = rng.standard_normal((n, num_features)).astype(rng.choice(["float32", "float64"]))
    if rng.random() < 0.4:
        X[rng.random(X.shape) < 0.2] = np.nan
    if rng.random() < 0.3:
        X[rng.random(X.shape) < 0.7] = 0.0
    signal = np.nan_to_num(X) @ rng.standard_normal((num_features, num_class))
    signal += rng.normal(scale=0.5, size=signal.shape)
    y = (signal > 0).astype(np.float32) if objective == "multi_label" else (signal * 3 + 5).astype(np.float32)
    if objective == "multi_quantile":
        y = y[:, 0]
        y[rng.random(n) < rng.uniform(0.05, 0.9)] = np.nan
    else:
        y[rng.random(y.shape) < rng.choice([0.0, 0.3, 0.6, 0.95, 1.0], size=num_class)] = np.nan
        y[rng.random(n) < 0.1] = np.nan
        if rng.random() < 0.5:  # missing where a feature is small, as for horizons that have not resolved
            y[np.nan_to_num(X[:, -1]) < rng.uniform(-1.0, 1.0), 1:] = np.nan
    y[0] = np.nan
    y[1], y[2] = 0.0, 1.0  # both classes in every target keep the initial log-odds finite
    params = _params(
        device, objective, num_class,
        num_leaves=int(rng.choice([2, 5, 15, 40])),
        max_bin=int(rng.choice([15, 63, 255])),
        lambda_l2=float(rng.choice([0.1, 1.0, 10.0])),
        min_data_in_leaf=1,
    )  # fmt: skip
    if rng.random() < 0.3:
        params["use_quantized_grad"] = True
    categorical = "auto"
    if rng.random() < 0.3 and not (device == "cuda" and params.get("use_quantized_grad")):
        X[:, 0] = rng.integers(0, 12, n)
        categorical = [0]
    if objective != "multi_quantile" and rng.random() < 0.4:
        params["target_weights"] = [float(w) for w in rng.choice([0.0, 0.1, 1.0, 5.0], size=num_class - 1)] + [1.0]
    if num_class > 16:
        params["sketch_method"] = str(rng.choice(["auto", "top_k", "random_sample", "random_proj"]))
    elif rng.random() < 0.3:
        params.update(sketch_method=str(rng.choice(["top_k", "random_sample", "random_proj"])), sketch_outputs=2)
    weight = rng.uniform(0.2, 3.0, n).astype(np.float32) if rng.random() < 0.4 else None
    data = X
    if categorical == "auto" and rng.random() < 0.3:
        scipy_sparse = pytest.importorskip("scipy.sparse")
        data = scipy_sparse.csr_matrix(X)

    train = flc.Dataset(
        data, y, weight=weight, params=params, categorical_feature=categorical, free_raw_data=False
    ).construct()
    np.testing.assert_array_equal(train.get_field("label_matrix"), y)
    boosting = str(rng.choice(["gbdt", "dart", "rf"]))
    if boosting != "gbdt":
        params.update(MODES[str(rng.choice([m for m in MODES if m.startswith(boosting)]))])
        params["feature_fraction"] = float(rng.choice([0.6, 0.9]))
        _check_mode(params, train, data, y, weight, 5)
        return params
    evals = {}
    bst = flc.train(params, train, 5, valid_sets=[train], callbacks=[flc.record_evaluation(evals)])
    raw = bst.predict(data, raw_score=True)
    assert np.isfinite(raw).all()
    np.testing.assert_allclose(
        next(iter(evals["training"].values()))[-1],
        _expected_metric(objective, raw, y, np.ones(n) if weight is None else weight),
        rtol=1e-4,
    )
    if objective == "multi_quantile":
        _check_quantile_leaves(bst, data, y, weight)
    else:
        _check_leaves(bst, data, y, objective, params["lambda_l2"], weight)
    return params


@pytest.mark.parametrize("seed", range(24))
def test_random_configurations_match_the_references(device, seed):
    _fuzz_case(seed, device)


def test_fully_labelled_subset_trains_like_its_own_dataset(device):
    X, Y = _make_data(n=1500, num_class=3, seed=3)
    Y = np.nan_to_num(Y)
    masked = Y.copy()
    masked[1000:, 1] = np.nan  # only outside the subset
    params = {**_params(device), "num_leaves": 7, "min_data_in_leaf": 5}
    rows = np.arange(1000)
    models = [
        flc.train(params, flc.Dataset(X, y, params=params, free_raw_data=False).subset(rows), 5).model_to_string()
        for y in (Y, masked)
    ]
    assert models[0] == models[1]


@pytest.mark.parametrize("with_logging", [False, True])
@pytest.mark.parametrize("labelled_first", [False, True])
def test_early_stopping_ignores_an_unlabelled_validation_set(device, with_logging, labelled_first):
    X, Y = _make_data(n=1200, num_class=3, seed=5)
    params = {**_params(device), "metric": "multi_rmse", "learning_rate": 0.05}
    train = flc.Dataset(X[:800], Y[:800], params=params)
    labelled = flc.Dataset(X[800:], Y[800:], reference=train)
    unlabelled = flc.Dataset(X[800:], np.full_like(Y[800:], np.nan), reference=train)
    sets = [labelled, unlabelled] if labelled_first else [unlabelled, labelled]
    callbacks = [flc.early_stopping(2, verbose=False)]
    if with_logging:  # a custom callback runs the loop in Python instead of C++
        callbacks.append(lambda env: None)
    alone = flc.train(params, train, 12, valid_sets=[labelled], callbacks=[flc.early_stopping(2, verbose=False)])
    both = flc.train(params, train, 12, valid_sets=sets, callbacks=callbacks)
    assert both.best_iteration == alone.best_iteration > 2
    only = flc.train(params, train, 6, valid_sets=[unlabelled], callbacks=[flc.early_stopping(2, verbose=False)])
    assert only.current_iteration() == 6
    # the core's own early stopping, without the callback
    booster = flc.Booster({**params, "early_stopping_round": 2}, train)
    booster.add_valid(unlabelled, "unlabelled")
    assert [booster.update() for _ in range(5)] == [False] * 5


def test_saved_target_weights_can_be_reused(device):
    X, Y = _make_data(n=600, num_class=3, seed=6)
    params = {**_params(device), "target_weights": [1.0, 0.5, 0.0]}
    loaded = flc.Booster(model_str=flc.train(params, flc.Dataset(X, Y), 2).model_to_string())
    assert loaded.params["tree_mode"] == "vector_leaf"
    assert flc.train(loaded.params, flc.Dataset(X, Y), 2).current_iteration() == 2


@pytest.mark.parametrize("container", [np.asarray, list, lambda y: y.reshape(-1, 1)])
def test_regressor_fits_multi_quantile_with_missing_labels(device, container):
    X, Y = _make_data(n=800, num_class=2, seed=7)
    y = np.nan_to_num(Y[:, 0])
    y[::7] = np.nan
    model = flc.FalcataRegressor(
        objective="multi_quantile", quantile_alpha=[0.1, 0.9], n_estimators=3, device_type=device, verbosity=-1
    ).fit(X, container(y))
    assert model.predict(X).shape == (800, 2)
    with pytest.raises(ValueError, match="NaN"):
        flc.FalcataRegressor(n_estimators=1, device_type=device).fit(X, y)


def test_quantile_sketch_ignores_where_missing_rows_are(device):
    # one label per row: a run of missing rows is not a target without labels
    X, y = _make_data("multi_quantile", n=600)
    y[:200] = np.nan
    order = np.random.default_rng(0).permutation(600)
    params = _params(device, "multi_quantile", sketch_method="random_sample", sketch_outputs=2)
    first, second = (_train(params, X[rows], y[rows], rounds=5) for rows in (np.arange(600), order))
    np.testing.assert_allclose(first.predict(X), second.predict(X), rtol=1e-4)


def test_honest_leaves_without_labels_back_off(device):
    X, y = _make_data("multi_quantile", n=2000)
    y[(X[:, 0] > 0) & (np.arange(2000) % 50 != 0)] = np.nan  # leaves in this half often lack a labelled estimation row
    params = _params(device, "multi_quantile", tree_mode="scalar", honest=True, num_leaves=31, boost_from_average=False)
    bst = _train(params, X, y, rounds=1)
    nodes = bst.trees_to_dataframe()
    values = nodes["value"][nodes["left_child"].isna()]
    assert np.all(values != 0.0)  # the labels are far from 0: a 0 would be the quantile of no rows


def test_rebuilt_subset_keeps_its_label_shape():
    X, Y = _make_data(n=300)
    subset = flc.Dataset(X, Y, free_raw_data=False).subset(np.arange(90)).construct()
    subset.set_categorical_feature([0]).construct()
    assert subset.get_label().shape == (90,)
    np.testing.assert_array_equal(subset.get_field("label_matrix"), Y[:90])


@pytest.mark.parametrize("params", [{"application": "multi_quantile"}, {"objective": "MULTI_QUANTILE"}])
def test_regressor_resolves_objective_aliases(params):
    X, y = _make_data("multi_quantile", n=300)
    y[::5] = np.nan
    model = flc.FalcataRegressor(**params, quantile_alpha=[0.1, 0.9], n_estimators=2, device_type="cpu", verbosity=-1)
    assert model.fit(X, y).predict(X).shape == (300, 2)


def test_random_sample_sketch_skips_targets_with_only_zero_weight_labels(device):
    X, Y = _make_data(n=600, num_class=1)
    Y = np.concatenate([Y, np.full((600, 19), np.nan, np.float32)], axis=1)
    Y[-1] = 1.0
    weight = np.ones(600, np.float32)
    weight[-1] = 0.0
    params = _params(device, num_class=20, sketch_method="random_sample", sketch_outputs=2)
    bst = _train(params, X, Y, rounds=10, weight=weight)
    assert all(tree["num_leaves"] > 1 for tree in bst.dump_model()["tree_info"])


@pytest.mark.parametrize("container", [np.asarray, lambda y: [[value] for value in y]])
def test_regressor_eval_labels_of_multi_quantile_may_be_missing(container):
    X, y = _make_data("multi_quantile", n=400)
    y[::5] = np.nan
    model = flc.FalcataRegressor(objective="multi_quantile", quantile_alpha=[0.1, 0.9], n_estimators=2, verbosity=-1)
    model.set_params(device_type="cpu").fit(X, container(y), eval_X=(X[:200],), eval_y=(container(y[:200]),))
    (history,) = model.evals_result_["valid_0"].values()
    assert np.isfinite(history).all()


@pytest.mark.parametrize("subset", [False, True])
def test_dataset_is_usable_after_a_failed_construction(subset):
    X, Y = _make_data(n=300)
    masked = _mask_labels(Y)
    data = flc.Dataset(X, masked, free_raw_data=False)
    if subset:
        data = data.subset(np.arange(200))
    bad = _params("cpu", post_prune_gamma=-1.0)
    with pytest.raises(flc.basic.FalcataError, match="post_prune_gamma"):
        flc.train(bad, data, 1)
    assert data._handle is None  # a NULL handle crashed the next use
    data._update_params({"post_prune_gamma": 0.0, "max_bin": 31})
    np.testing.assert_array_equal(data.construct().get_field("label_matrix"), masked[:200] if subset else masked)
    assert flc.train(_params("cpu"), data, 2).num_trees() == 2


def _labels_missing_in_the_latest_half(seed, num_class=3, n=4000):
    """Return X, the noise-free targets, and labels whose auxiliary targets are unknown in the later half of time."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 6))
    X[:, 5] = rng.random(n)  # time, which no target depends on
    target = X[:, :5] @ np.random.default_rng(99).standard_normal((5, num_class))
    Y = (target + rng.standard_normal(target.shape)).astype(np.float32)
    Y[X[:, 5] > 0.5, 1:] = np.nan
    return X, target, Y


@pytest.mark.parametrize("sketch", [{}, {"sketch_outputs": 2}, {"sketch_method": "random_sample", "sketch_outputs": 2}])
def test_labels_missing_over_time_do_not_hurt_vector_leaves(device, sketch):
    X, target, Y = _labels_missing_in_the_latest_half(0)
    test_X, test_target, _ = _labels_missing_in_the_latest_half(1)

    def fit(tree_mode, **extra):
        params = _params(device, tree_mode=tree_mode, num_leaves=31, learning_rate=0.1, min_data_in_leaf=20)
        bst = _train({**params, **extra}, X, Y, 80)
        gain = bst.feature_importance("gain")
        return np.sqrt(np.mean((bst.predict(test_X) - test_target) ** 2)), gain[5] / gain.sum()

    scalar, _ = fit("scalar")
    vector, share_of_time = fit("vector_leaf", **sketch)
    assert vector < 1.25 * scalar
    assert share_of_time < 0.05


def test_sketching_with_missing_labels_keeps_real_targets(device, capfd):
    X, _, Y = _labels_missing_in_the_latest_half(2, n=1000)

    def trees(**extra):
        params = _params(device, **{"sketch_outputs": 2, "verbosity": 1, **extra})
        text = _train(params, X, Y, 2).model_to_string().split("parameters:")[0]
        out = capfd.readouterr()
        return text, out.out + out.err

    auto, log = trees()
    assert log.count("sketch_method=auto uses top_k instead of random_proj with missing labels") == 1
    text, log = trees(sketch_method="top_k")
    assert text == auto
    assert "uses top_k" not in log
    projected, log = trees(sketch_method="random_proj")
    assert log.count("sketch_method=random_proj mixes the targets") == 1
    assert projected != auto
    _, log = trees(lambda_l1=0.1)  # both reasons for top_k: one line
    assert log.count("uses top_k instead of random_proj") == 1


def test_leaf_limits_can_be_reset_when_missing_labels_already_chose_top_k(device):
    X, _, Y = _labels_missing_in_the_latest_half(3, n=1000)
    params = _params(device, sketch_outputs=2)
    bst = flc.Booster(params, flc.Dataset(X, Y, params=params))
    bst.update()
    bst.reset_parameter({"lambda_l1": 1.0})
    bst.update()
    explicit = _params(device, sketch_outputs=2, sketch_method="top_k")
    other = flc.Booster(explicit, flc.Dataset(X, Y, params=explicit))
    other.update()
    other.reset_parameter({"lambda_l1": 1.0})
    other.update()
    np.testing.assert_array_equal(bst.predict(X), other.predict(X))


def test_cv_reports_a_fold_without_labels():
    X, Y = _make_data(n=600)
    Y[:200] = np.nan
    folds = [(np.arange(200, 600), np.arange(200)), (np.arange(400), np.arange(400, 600))]
    params = _params("cpu")

    def cv(**kwargs):
        return flc.cv(params, flc.Dataset(X, Y, params=params), 4, folds=folds, **kwargs)

    with pytest.warns(UserWarning, match="at least one fold gives NaN"):
        result = cv()
    assert np.isnan(result["valid multi_rmse-mean"]).all()
    for others in ([], [lambda env: None]):  # the loop in C++, and the one in Python
        with pytest.raises(ValueError, match="Early stopping cannot use 'multi_rmse'"):
            cv(callbacks=[flc.early_stopping(2, verbose=False), *others])


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs CUDA")
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_missing_labels_need_one_gpu(objective):
    X, y = _make_data(objective, n=300)
    y[::3] = np.nan
    with pytest.raises(flc.basic.FalcataError, match="not supported with num_gpu > 1"):
        _train(_params("cuda", objective, num_gpu=2), X, y, 1)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("objective", ["multi_regression", "multi_label"])
def test_out_of_bag_stopping_measures_labelled_rows_only(device, objective, weighted):
    # A single-target model with weight 0 in place of the missing labels never sees one.
    X, y = _make_data(objective, n=2000, num_class=4)
    y[:, :3] = _mask_labels(y[:, :3])
    weight = np.random.default_rng(5).uniform(0.5, 2.0, len(X)) if weighted else np.ones(len(X))
    extra = {
        "tree_mode": "scalar",
        "bagging_freq": 1,
        "bagging_fraction": 0.6,
        "oob_early_stopping_window": 4,
        "min_data_in_leaf": 20,
    }
    params = _params(device, objective, num_class=4, **extra)
    multi = _train(params, X, y, rounds=150, weight=weight if weighted else None)
    stops = multi.oob_stop_iterations()
    assert (stops > 0).all()
    single = {"multi_regression": "regression", "multi_label": "binary"}[objective]
    for t in range(4):
        known = ~np.isnan(y[:, t])
        params = _params(device, single, **extra)
        del params["num_class"]
        model = _train(params, X, np.nan_to_num(y[:, t]), rounds=150, weight=np.where(known, weight, 0.0))
        assert model.current_iteration() == stops[t]


@pytest.mark.parametrize("objective", ["regression", "quantile", "binary"])
def test_single_target_objectives_refuse_missing_labels_of_a_view(device, objective):
    X, y = _make_data("multi_label")
    y = y[:, 0]
    y[40] = np.nan
    params = _params(device, objective, tree_mode="scalar")
    del params["num_class"]
    data = flc.Dataset(X, y, params=params, free_raw_data=False).construct()
    with pytest.raises(flc.basic.FalcataError, match="NaN at row 10,"):
        flc.train(params, data.subset(np.arange(30, 200)), 2)
    flc.train(params, data.subset(np.arange(50, 400)), 2)


def test_rebuilt_file_dataset_keeps_its_missing_labels(tmp_path):
    X, y = _make_data("multi_quantile", n=400)
    y[[7, 90]] = np.nan
    path = tmp_path / "train.csv"
    np.savetxt(path, np.column_stack([y, X]), delimiter=",", fmt="%g")
    data = flc.Dataset(str(path), params={"label_column": 0, "verbosity": -1}, free_raw_data=False).construct()
    data.set_categorical_feature([0]).construct()
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(data.get_field("label_matrix"))), [7, 90])
