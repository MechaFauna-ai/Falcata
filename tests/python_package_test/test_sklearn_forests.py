# coding: utf-8
"""Scikit-learn-style forests: FalcataExtraTrees* and FalcataRandomForest*."""

import ctypes
import inspect
import math
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest
import sklearn
from scipy import sparse, stats
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import parametrize_with_checks

import falcata as flc
from falcata.basic import _has_metal_predictor
from falcata.ranger import _resolve_max_features

DEVICES = ["cpu"]
if os.environ.get("TASK") == "cuda":
    DEVICES.append("cuda")
if _has_metal_predictor():
    DEVICES.append("metal")
FORESTS = [
    flc.FalcataExtraTreesClassifier,
    flc.FalcataExtraTreesRegressor,
    flc.FalcataRandomForestClassifier,
    flc.FalcataRandomForestRegressor,
]
EXTRA_TREES = FORESTS[:2]
RANDOM_FORESTS = FORESTS[2:]


def _expected_failures(estimator):
    return estimator._xfail_checks


def _parametrize_with_checks(estimators):
    # scikit-learn < 1.6 has no expected_failed_checks
    if "expected_failed_checks" in inspect.signature(parametrize_with_checks).parameters:
        return parametrize_with_checks(estimators, expected_failed_checks=_expected_failures)
    return parametrize_with_checks([est for est in estimators if not _expected_failures(est)])


@_parametrize_with_checks([cls(n_estimators=20, device=device) for cls in FORESTS for device in DEVICES])
def test_sklearn_integration(estimator, check):
    check(estimator)


# ---------------------------------------------------------------------------------------------------------------------
# An independent check of grown extra-trees. It does not repeat the random draws; it verifies everything that must hold
# whatever was drawn.


def _impurity_term(y, w, n_classes):
    """Weighted sum of squares explained by a node's prediction."""
    if n_classes is None:
        return np.sum(w * y) ** 2 / np.sum(w)
    return np.sum(np.bincount(y, weights=w, minlength=n_classes) ** 2) / np.sum(w)


def audit_tree(
    info,
    X,
    y,
    draws,
    weight,
    n_classes,
    *,
    mtry,
    min_split,
    min_leaf,
    min_weight,
    max_depth,
    best=False,
):
    """Route the training rows through one tree and check each node. Returns the gain per feature.

    ``best``: a random forest, which takes the best threshold of a feature instead of a random one.
    """
    # with more distinct values than bins, rows of one bin cannot be separated
    trains = X[weight > 0]
    lossless = [len(np.unique(x[~np.isnan(x)])) <= 254 for x in trains.T]
    gains = np.zeros(X.shape[1])
    min_weight = min_weight * np.sum(draws * weight)
    slack = 1.0 + 1e-6  # fixed-point weights
    y_scale = 1.0 if n_classes is not None else max(1e-30, np.abs(y - y.mean()).max())
    y0 = y if n_classes is not None else (y - y.mean()) / y_scale
    stack = [(0, np.flatnonzero((draws > 0) & (weight > 0)), 0)]
    visited = 0
    while stack:
        node, rows, depth = stack.pop()
        visited += 1
        w = draws[rows] * weight[rows]
        assert info["leaf_count"][node] == draws[rows].sum()
        value = info["prediction"][node]
        if n_classes is None:
            assert abs(value - np.average(y[rows], weights=w)) <= 1e-6 * (y_scale + abs(y.mean()))
        else:
            np.testing.assert_allclose(
                value,
                np.bincount(y[rows], weights=w, minlength=n_classes) / w.sum(),
                rtol=0,
                atol=1e-6,
            )
        may_split = (
            len(np.unique(y[rows])) > 1
            and len(rows) >= max(min_split, 2 * min_leaf)
            and w.sum() * slack >= 2 * min_weight
            and (max_depth is None or depth < max_depth)
        )
        left, right = info["left_child"][node], info["right_child"][node]
        if left < 0:
            if may_split and min_leaf == 1 and min_weight == 0:  # then any feature that varies can be split
                for f in np.flatnonzero(lossless):
                    x = X[rows, f]
                    present = x[~np.isnan(x)]
                    assert len(np.unique(present)) + (len(present) < len(x)) <= 1
            continue
        assert may_split
        f, threshold = info["split_feature"][node], info["split_threshold"][node]
        x = X[rows, f]
        missing = np.isnan(x)
        goes_left = np.where(missing, info["default_left"][node], x <= threshold)
        n_left = goes_left.sum()
        assert min_leaf <= n_left <= len(rows) - min_leaf
        assert min(w[goes_left].sum(), w[~goes_left].sum()) * slack >= min_weight
        present = x[~missing]
        if threshold < np.inf:
            assert present.min() <= threshold < present.max()
            if best and lossless[f]:  # halfway between two neighbouring values of the node
                below, above = (
                    present[present <= threshold].max(),
                    present[present > threshold].min(),
                )
                assert threshold == (float(below) + float(above)) / 2
        else:  # present against missing
            assert missing.any()
            if best:
                assert not info["default_left"][node]
            else:  # when the present values are equal or share a bin
                assert not lossless[f] or present.min() == present.max()

        def gain(mask, rows=rows, w=w):
            children = sum(_impurity_term(y0[rows][m], w[m], n_classes) for m in (mask, ~mask))
            return children - _impurity_term(y0[rows], w, n_classes)

        chosen = gain(goes_left)
        tol = (1e-5 if best else 1e-6) * max(1.0, w.sum())
        if missing.any() and len(np.unique(present)) > 1:
            other = np.where(missing, not info["default_left"][node], x <= threshold)
            valid = min(other.sum(), (~other).sum()) >= min_leaf
            if valid and min(w[other].sum(), w[~other].sum()) > min_weight * slack:
                assert chosen >= gain(other) - tol
        elif not missing.any():
            assert info["default_left"][node] == (n_left > len(rows) - n_left)
        if mtry == X.shape[1] and all(lossless) and not np.isnan(X).any():
            # a feature with two values has one possible cut, so the winner cannot be worse than any of those
            for g in range(X.shape[1]):
                xg = X[rows, g]
                mask = xg == xg.min()
                valid = len(np.unique(xg)) == 2 and min_leaf <= mask.sum() <= len(rows) - min_leaf
                if valid and min(w[mask].sum(), w[~mask].sum()) > min_weight * slack:
                    assert chosen >= gain(mask) - tol
        if best and mtry == X.shape[1] and all(lossless) and X.shape[1] <= 7 and len(rows) <= 200:
            for g in range(X.shape[1]):
                xg = X[rows, g]
                for cut in np.unique(xg[~np.isnan(xg)]):
                    for mask in (xg <= cut, (xg <= cut) | np.isnan(xg)):
                        valid = min_leaf <= mask.sum() <= len(rows) - min_leaf
                        if valid and min(w[mask].sum(), w[~mask].sum()) > min_weight * slack:
                            assert chosen >= gain(mask) - tol
        gains[f] += max(0.0, chosen)
        stack.append((left, rows[goes_left], depth + 1))
        stack.append((right, rows[~goes_left], depth + 1))
    assert visited == len(info["left_child"])
    return gains


def assert_same_trees(a, b):
    """The same splits and leaf counts, whatever the order in which the nodes were grown."""
    for t in range(a._num_trees_fit):
        ta, tb = a.tree_info(t), b.tree_info(t)
        assert len(ta["left_child"]) == len(tb["left_child"])
        stack = [(0, 0)]
        while stack:
            i, j = stack.pop()
            for key in (
                "split_feature",
                "split_threshold",
                "default_left",
                "leaf_count",
            ):
                assert ta[key][i] == tb[key][j], f"tree {t}, {key}"
            assert (ta["left_child"][i] < 0) == (tb["left_child"][j] < 0)
            if ta["left_child"][i] >= 0:
                stack += [(ta[c][i], tb[c][j]) for c in ("left_child", "right_child")]


def assert_same_model(a, b, X):
    for t in range(a._num_trees_fit):
        ta, tb = a.tree_info(t), b.tree_info(t)
        # node ids depend on the order of growth; the trees do not
        stack = [(0, 0)]
        while stack:
            i, j = stack.pop()
            for key in (
                "split_feature",
                "split_threshold",
                "default_left",
                "leaf_count",
                "prediction",
            ):
                np.testing.assert_array_equal(ta[key][i], tb[key][j], err_msg=f"tree {t}, {key}")
            children = [(ta[c][i], tb[c][j]) for c in ("left_child", "right_child")]
            assert all((x < 0) == (y < 0) for x, y in children)
            stack += [c for c in children if c[0] >= 0]
    np.testing.assert_array_equal(a._predict_raw(X)[0], b._predict_raw(X)[0])
    np.testing.assert_array_equal(a.feature_importances_, b.feature_importances_)
    np.testing.assert_array_equal(a.oob_predictions_, b.oob_predictions_)


def run_fuzz_case(seed, devices, forest="extra_trees"):
    """One random problem: audit the trees. The extra-trees of all devices must be the same."""
    best = forest == "random_forest"
    rng = np.random.default_rng(seed)
    n = int(rng.choice([2, 5, 30, 200, 700, 3000, 12000], p=[0.05, 0.1, 0.2, 0.3, 0.2, 0.1, 0.05]))
    p = int(rng.choice([1, 2, 3, 7, 20, 70]))
    if n == 12000:
        p = min(p, 7)
    n_classes = None if rng.random() < 0.5 else int(rng.choice([2, 3, 8, 40]))
    # mostly few distinct values: the binning is then lossless and every statement of the audit holds
    X = np.empty((n, p), dtype=np.float32)
    for f in range(p):
        levels = int(rng.choice([1, 2, 2, 5, 50, 200]))
        X[:, f] = rng.permutation(rng.normal(size=levels) * 10.0 ** rng.integers(-3, 4))[rng.integers(0, levels, n)]
        kind = rng.random()
        if kind < 0.1:
            X[:, f] = rng.normal(size=n)
        elif kind < 0.2:  # mostly zero
            X[:, f] = np.where(rng.random(n) < rng.choice([0.03, 0.3]), rng.normal(size=n), 0.0)
    if rng.random() < 0.4:
        X[rng.random((n, p)) < rng.choice([0.02, 0.3, 0.9])] = np.nan
    signal = np.nan_to_num(X[:, 0]) / (np.nanstd(X[:, 0]) + 1.0 if np.isfinite(X[:, 0]).any() else 1.0)
    signal = signal + rng.normal(size=n)
    if n_classes is None:
        y = (signal * 10.0 ** rng.integers(-3, 4) + rng.choice([0.0, 100.0])).astype(np.float32)
        if rng.random() < 0.3:
            y = np.round(y)
    else:
        y = np.clip(((stats.rankdata(signal) - 1) / n * n_classes).astype(int), 0, n_classes - 1)
        y[: min(n, 2)] = [0, 1][: min(n, 2)]
    weight = None
    if rng.random() < 0.5:
        weight = rng.choice(
            [
                rng.random(n),
                rng.integers(0, 4, n).astype(float),
                10.0 ** rng.uniform(-3, 3, n),
            ]
        )
        weight[: min(n, 2)] = 1.0
    bootstrap = bool(rng.random() < 0.4)
    params = {
        "n_estimators": int(rng.integers(1, 6)),
        "max_features": [None, "sqrt", "log2", 0.5, 1][rng.integers(5)],
        "min_samples_split": int(rng.choice([2, 2, 5, 30])),
        "min_samples_leaf": int(rng.choice([1, 1, 1, 4, 20])),
        "min_weight_fraction_leaf": float(rng.choice([0.0, 0.0, 0.01, 0.3])),
        "max_depth": [None, None, 1, 6][rng.integers(4)],
        "bootstrap": bootstrap,
        "max_samples": 0.6 if bootstrap and rng.random() < 0.5 else None,
        "random_state": int(rng.integers(2**31)),
        "n_jobs": int(rng.choice([1, 3])),
    }
    if best:
        if bootstrap and rng.random() < 0.3:
            params["max_samples"] = int(rng.integers(1, n + 1))
    class_weight = None
    if n_classes is not None and rng.random() < 0.3:
        class_weight = {c: float(rng.uniform(0.1, 5.0)) for c in range(n_classes)}
        if rng.random() < 0.4:  # class 0 has a row with a positive weight
            class_weight.update({c: 0.0 for c in range(1, n_classes) if rng.random() < 0.5})
    data = sparse.csr_matrix(np.nan_to_num(X)) if rng.random() < 0.15 else X
    if data is not X:
        X = np.nan_to_num(X)
    models = []
    for device in devices:
        if n_classes is None:
            model = (flc.FalcataRandomForestRegressor if best else flc.FalcataExtraTreesRegressor)(
                **params, device=device
            )
        else:
            model = (flc.FalcataRandomForestClassifier if best else flc.FalcataExtraTreesClassifier)(
                **params, class_weight=class_weight, device=device
            )
        # inbag counts are needed by the audit but are not an estimator parameter
        original = model._fit_core
        model._fit_core = lambda *a, original=original, **k: original(*a, **{**k, "keep_inbag": True})
        model.fit(data, y, sample_weight=weight)
        del model._fit_core
        assert model.used_cuda_ == (device == "cuda")
        models.append(model)
    if n_classes is not None:
        y = np.searchsorted(models[0].classes_, y)
        n_classes = len(models[0].classes_)
    # the weights of a random forest only decide which rows are drawn
    w = np.ones(n) if weight is None or best else weight / weight.max()
    if class_weight is not None:
        w = w * np.array([class_weight[c] for c in models[0].classes_])[y]
    for model in models if best else models[:1]:
        gains = np.zeros(p)
        check_importances = True
        for t in range(params["n_estimators"]):
            tree_gains = audit_tree(
                model.tree_info(t),
                X,
                y.astype(float) if n_classes is None else y,
                model.inbag_counts_[:, t].astype(np.int64),
                w,
                n_classes,
                mtry=_resolve_max_features(params["max_features"], p),
                min_split=params["min_samples_split"],
                min_leaf=params["min_samples_leaf"],
                min_weight=params["min_weight_fraction_leaf"],
                max_depth=params["max_depth"],
                best=best,
            )
            noise = 0 < tree_gains.sum() <= 1e-6 * w.sum()
            check_importances &= not noise
            gains += tree_gains / tree_gains.sum() if tree_gains.sum() > 0 else 0.0
        if check_importances and gains.sum() > 0:
            np.testing.assert_allclose(
                model.feature_importances_,
                gains / gains.sum(),
                rtol=0,
                atol=1e-3 if best else 1e-4,
            )
        assert_same_model(model, pickle.loads(pickle.dumps(model)), X)
    for other in models[1:]:
        if not best:
            assert_same_model(models[0], other, X)
        elif n_classes is not None and class_weight is None:  # otherwise rounding can decide between equal gains
            assert_same_trees(models[0], other)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("share", [0.03, 0.1])
def test_mostly_zero_features_keep_their_resolution(share, device):
    rng = np.random.default_rng(0)
    X = np.zeros((20000, 1), dtype=np.float32)
    nonzero = rng.random(len(X)) < share
    X[nonzero, 0] = rng.random(nonzero.sum())
    grid = np.linspace(0.01, 0.99, 500, dtype=np.float32)[:, None]
    for cls in (flc.FalcataExtraTreesRegressor, flc.FalcataRandomForestRegressor):
        model = cls(50, max_features=1.0, device=device).fit(X, np.sin(12 * X[:, 0]))
        assert np.sqrt(np.mean((model.predict(grid) - np.sin(12 * grid[:, 0])) ** 2)) < 0.03
        # zero is not mixed with other values
        np.testing.assert_allclose(model.predict(np.zeros((1, 1))), 0.0, atol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_importances_are_averaged_over_trees_as_in_sklearn(device):
    X, y = load_diabetes(return_X_y=True)
    params = {
        "n_estimators": 300,
        "max_depth": 3,
        "max_features": 0.3,
        "random_state": 0,
    }
    ours = flc.FalcataExtraTreesRegressor(**params, device=device).fit(X, y).feature_importances_
    np.testing.assert_allclose(ours, ExtraTreesRegressor(**params).fit(X, y).feature_importances_, atol=0.03)
    np.testing.assert_allclose(ours.sum(), 1.0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("params", [{}, {"class_weight": "balanced"}, {"class_weight": {"a": 2.0}}])
@pytest.mark.parametrize("cls", [flc.FalcataExtraTreesClassifier, flc.FalcataRandomForestClassifier])
def test_a_single_class_is_accepted(cls, params, device):
    X = np.random.default_rng(0).normal(size=(30, 3))
    model = cls(5, bootstrap=True, device=device, **params).fit(X, ["a"] * 30)
    for m in (model, pickle.loads(pickle.dumps(model))):
        assert list(m.predict(X)) == ["a"] * 30
        np.testing.assert_array_equal(m.predict_proba(X), np.ones((30, 1)))
        assert m.oob_predictions_.shape == (30, 1)
        assert m.tree_info(0)["prediction"].shape == (1, 1)


@pytest.mark.parametrize("seed", range(60))
def test_extra_trees_fuzz(seed):
    run_fuzz_case(seed, DEVICES)


@pytest.mark.parametrize("seed", range(40))
def test_random_forest_fuzz(seed):
    run_fuzz_case(seed, DEVICES, "random_forest")


# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_thresholds_and_features_are_uniform(device):
    # stumps: the threshold is uniform between the smallest and the largest value, not among the values
    x = np.concatenate([np.linspace(0.0, 0.1, 99), [1.0]]).astype(np.float32)[:, None]
    y = np.arange(100.0)
    model = flc.FalcataExtraTreesRegressor(4000, max_depth=1, random_state=3, device=device).fit(x, y)
    thresholds = np.array([model.tree_info(t)["split_threshold"][0] for t in range(4000)])
    assert stats.kstest(thresholds, "uniform").pvalue > 1e-3

    n_trees = 20000
    rng = np.random.default_rng(0)
    for p in (2, 3, 5, 16, 17, 33):
        X = rng.normal(size=(20, p)).astype(np.float32)
        model = flc.FalcataExtraTreesRegressor(n_trees, max_depth=1, max_features=1, random_state=5, device=device)
        model.fit(X, np.arange(20.0))
        features = [model.tree_info(t)["split_feature"][0] for t in range(n_trees)]
        assert stats.chisquare(np.bincount(features, minlength=p)).pvalue > 1e-3
        # Two draws: feature a wins when it is drawn, and b when b is drawn without a. That tests the pairs.
        y = np.arange(20.0)
        X = np.zeros((20, p), dtype=np.float32)
        a, b = rng.choice(p, 2, replace=False)
        X[:, a] = y >= 10
        X[:, b] = y >= 13
        others = np.setdiff1d(np.arange(p), [a, b])
        X[:, others] = (y == 0)[:, None]
        model = flc.FalcataExtraTreesRegressor(n_trees, max_depth=1, max_features=2, random_state=6, device=device)
        model.fit(X, y)
        features = np.array([model.tree_info(t)["split_feature"][0] for t in range(n_trees)])
        p_a = 2 / p
        p_b = 2 / p * (p - 2) / (p - 1)
        for feature, expected in ((a, p_a), (b, p_b)):
            assert stats.binomtest(int(np.sum(features == feature)), n_trees, min(1.0, expected)).pvalue > 1e-3


@pytest.mark.parametrize("device", DEVICES)
def test_ranger_rules_feature_draws_are_uniform(device):
    """Issue #1349: rules='ranger' draws split candidates uniformly across all features."""
    y = np.arange(200) % 2
    for p in (3, 5, 12, 17, 28, 33):
        X = np.repeat(np.arange(200.0)[:, None], p, axis=1)
        model = flc.FalcataRandomForestClassifier(
            400,
            max_features=1,
            bootstrap=False,
            random_state=7,
            min_samples_split=2,
            rules="ranger",
            device=device,
        ).fit(X, y)
        counts = np.zeros(p)
        for t in range(400):
            info = model.tree_info(t)
            np.add.at(counts, info["split_feature"][info["left_child"] >= 0], 1)
        assert stats.chisquare(counts).pvalue > 1e-3, f"device={device} p={p} shares={counts / counts.sum() * p}"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cls", [flc.FalcataExtraTreesRegressor, flc.FalcataRandomForestRegressor])
def test_constant_candidates_are_drawn_again(cls, device):
    X = np.zeros((40, 30), dtype=np.float32)
    X[:, 17] = np.arange(40)
    y = np.arange(40.0)
    model = cls(5, max_features=1, bootstrap=False, device=device).fit(X, y)
    np.testing.assert_allclose(model.predict(X), y, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_random_forest_splits_as_sklearn(device):
    # a chain as deep as there are rows: no depth cap
    X, y = np.arange(60.0)[:, None], 2.0 ** np.arange(60)
    model = flc.FalcataRandomForestRegressor(1, bootstrap=False, device=device).fit(X, y)
    np.testing.assert_allclose(model.predict(X), y, rtol=1e-6)
    # XOR: the first split has no gain
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 5, dtype=float)
    y = (X[:, 0] != X[:, 1]).astype(int)
    model = flc.FalcataRandomForestClassifier(5, bootstrap=False, device=device).fit(X, y)
    np.testing.assert_array_equal(model.predict_proba(X)[:, 1], y)
    # missing against present
    X = np.array([[1.0], [1.0], [np.nan], [np.nan]])
    model = flc.FalcataRandomForestRegressor(1, bootstrap=False, device=device).fit(X, [0, 0, 1, 1])
    np.testing.assert_array_equal(model.predict(X), [0, 0, 1, 1])
    # rounding must not split constant nodes
    y = np.repeat([1e6 + 0.1, 1e6 + 0.7], 50)
    model = flc.FalcataRandomForestRegressor(3, device=device).fit(np.arange(100.0)[:, None], y)
    assert max(len(model.tree_info(t)["left_child"]) for t in range(3)) == 3
    # min_samples_leaf is the size of a leaf
    X, y = load_diabetes(return_X_y=True)
    model = flc.FalcataRandomForestRegressor(5, bootstrap=False, min_samples_leaf=50, device=device).fit(X, y)
    assert min(np.unique(leaves, return_counts=True)[1].min() for leaves in model.apply(X).T) >= 50


@pytest.mark.parametrize("device", DEVICES)
def test_random_forest_matches_sklearn_accuracy(device):
    # one-hot columns: most drawn features are constant in a small node
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 40, (6000, 2))
    X = np.concatenate([np.eye(40)[codes[:, 0]], np.eye(40)[codes[:, 1]]], axis=1)
    y = (rng.permutation(40)[codes[:, 0]] + rng.permutation(40)[codes[:, 1]]) % 3
    cases = [(X, y)] + [data(return_X_y=True) for data in (load_iris, load_breast_cancer, load_digits)]
    for ours, theirs, problems, slack in (
        (flc.FalcataRandomForestClassifier, RandomForestClassifier, cases, 0.02),
        (
            flc.FalcataRandomForestRegressor,
            RandomForestRegressor,
            [load_diabetes(return_X_y=True)],
            0.02,
        ),
    ):
        for X, y in problems:
            Xt, Xv, yt, yv = train_test_split(X, y, random_state=0)
            score = [
                np.mean([cls(100, random_state=s, **kw).fit(Xt, yt).score(Xv, yv) for s in range(3)])
                for cls, kw in ((ours, {"device": device}), (theirs, {"n_jobs": 4}))
            ]
            assert score[0] > score[1] - slack


@pytest.mark.parametrize("device", DEVICES)
def test_ranger_keeps_its_own_rules(device):
    X, y = load_diabetes(return_X_y=True)
    model = flc.ranger(X, y, num_trees=4, device=device)
    expected = {
        "rules": "ranger",
        "max_features": "sqrt",
        "min_samples_split": 5,
        "min_samples_leaf": 1,
    }
    assert {k: model.get_params()[k] for k in expected} == expected
    assert_same_model(model, clone(model).fit(X, y), X)
    assert_same_model(model, flc.ranger(X, y, num_trees=4, mtry=0, device=device), X)
    with pytest.raises(ValueError, match="min_samples_split"):
        flc.FalcataRandomForestRegressor(rules="ranger", min_samples_leaf=2, device=device).fit(X, y)
    with pytest.raises(ValueError, match="rules must be"):
        flc.FalcataRandomForestRegressor(rules="R", device=device).fit(X, y)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bootstrap", [False, True])
def test_extra_trees_match_sklearn_accuracy(device, bootstrap):
    def average_score(falcata_cls, sklearn_cls, X, y):
        Xt, Xv, yt, yv = train_test_split(X, y, random_state=0)
        seeds = range(3)
        ours = [falcata_cls(200, bootstrap=bootstrap, random_state=s, device=device).fit(Xt, yt) for s in seeds]
        theirs = [sklearn_cls(200, bootstrap=bootstrap, random_state=s, n_jobs=4).fit(Xt, yt) for s in seeds]
        return [np.mean([m.score(Xv, yv) for m in models]) for models in (ours, theirs)]

    for data in (load_iris, load_breast_cancer, load_digits):
        ours, theirs = average_score(
            flc.FalcataExtraTreesClassifier,
            ExtraTreesClassifier,
            *data(return_X_y=True),
        )
        assert ours > theirs - 0.015
    ours, theirs = average_score(
        flc.FalcataExtraTreesRegressor,
        ExtraTreesRegressor,
        *load_diabetes(return_X_y=True),
    )
    assert ours > theirs - 0.02


def test_max_features_mapping():
    def ours(value, p):
        return _resolve_max_features(value, p)

    X = np.random.default_rng(0).normal(size=(12, 64))
    for p in (1, 2, 3, 10, 50, 64):
        for value in ("sqrt", "log2", None, 1, 0.01, 0.3, 0.5, 1.0, np.int64(1)):
            reference = ExtraTreesRegressor(1, max_features=value).fit(X[:, :p], X[:, 0])
            assert ours(value, p) == reference.estimators_[0].max_features_, (value, p)
        assert ours(p + 5, p) == p
        assert ours(np.float32(0.3), p) == ours(0.3, p)
    for value in ("auto", 0, -1, 0.0, 1.5, True, np.nan, [1]):
        with pytest.raises(ValueError, match="max_features"):
            ours(value, 10)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cls", FORESTS)
def test_max_features_is_resolved_at_fit_time(cls, device):
    rng = np.random.default_rng(0)
    model = cls(10, max_features="sqrt", random_state=1, device=device)
    for p in (4, 25):
        X = rng.normal(size=(150, p))
        y = (X[:, 0] > 0).astype(int)
        model.fit(X, y)
        assert model.max_features == "sqrt"
        explicit = clone(model).set_params(max_features=math.isqrt(p)).fit(X, y)
        assert_same_model(model, explicit, X)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cls", FORESTS)
def test_sklearn_tools(cls, device):
    X, y = load_iris(return_X_y=True)
    est = cls(15, random_state=0, device=device)
    assert clone(est).get_params() == est.get_params()
    pipe = make_pipeline(StandardScaler(), est)
    assert cross_val_score(pipe, X, y, cv=3).min() > (0.85 if "Classifier" in cls.__name__ else -1.0)
    grid = GridSearchCV(est, {"max_features": ["sqrt", 1.0], "min_samples_leaf": [1, 3]}, cv=3).fit(X, y)
    assert grid.best_estimator_.get_params()["max_features"] in ("sqrt", 1.0)


@pytest.mark.parametrize("cls", FORESTS)
def test_pickle(cls):
    X, y = load_iris(return_X_y=True)
    assert not pickle.loads(pickle.dumps(cls())).__sklearn_is_fitted__()
    model = cls(10, random_state=0, device="cpu").fit(X, y)
    copy = pickle.loads(pickle.dumps(model))
    assert_same_model(model, copy, X)
    np.testing.assert_array_equal(model.apply(X), copy.apply(X))
    assert_same_model(model, pickle.loads(pickle.dumps(copy)), X)


def test_pickled_quantile_forest_and_standard_errors():
    X, y = load_diabetes(return_X_y=True)
    model = flc.FalcataRandomForestRegressor(30, quantreg=True, keep_inbag=True, device="cpu").fit(X, y)
    copy = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(model.predict_quantiles(X), copy.predict_quantiles(X))
    for a, b in zip(model.predict(X, se="infjack"), copy.predict(X, se="infjack"), strict=True):
        np.testing.assert_array_equal(a, b)


def test_corrupted_forest_buffer_is_refused():
    X, y = load_iris(return_X_y=True)
    good = flc.FalcataExtraTreesClassifier(3, device="cpu").fit(X, y).__getstate__()["_forest_bytes"]

    def load(buffer):
        handle = ctypes.c_void_p()
        code = flc.basic._LIB.FLC_RangerForestLoadFromBuffer(buffer, ctypes.c_int64(len(buffer)), ctypes.byref(handle))
        if code == 0:
            flc.basic._LIB.FLC_RangerForestFree(handle)
        return code

    assert load(good) == 0
    for size in [0, 1, 4, 8, len(good) // 2, len(good) - 1]:
        assert load(good[:size]) != 0
    assert load(b"XXXX" + good[4:]) != 0
    assert load(good + b"\0") != 0
    rng = np.random.default_rng(0)
    for _ in range(300):  # a flipped byte may leave a valid forest, but must not crash
        bad = bytearray(good)
        bad[rng.integers(len(bad))] ^= int(rng.integers(1, 256))
        load(bytes(bad))


@pytest.mark.parametrize("device", DEVICES)
def test_sample_weight_and_class_weight(device):
    X, y = load_iris(return_X_y=True)
    y = np.array(["a", "b", "c"])[y]
    rng = np.random.default_rng(0)
    w = rng.integers(0, 3, len(y))

    def fit(X, y, sample_weight=None, **params):
        model = flc.FalcataExtraTreesClassifier(10, max_depth=3, random_state=0, device=device, **params)
        return model.fit(X, y, sample_weight=sample_weight).predict_proba(X_ref)

    X_ref = X
    # an integer weight is the same as repeating the row
    np.testing.assert_allclose(fit(X, y, w), fit(np.repeat(X, w, axis=0), np.repeat(y, w)), atol=1e-6)
    # only relative weights matter, also far outside the float32 range
    np.testing.assert_array_equal(fit(X, y, w), fit(X, y, w * 1e60))
    # class weights are row weights
    cw = {"a": 1.0, "b": 4.0, "c": 0.5}
    np.testing.assert_allclose(fit(X, y, class_weight=cw), fit(X, y, np.array([cw[c] for c in y])), atol=1e-6)
    with pytest.raises(ValueError, match="positive"):
        fit(X, y, np.zeros(len(y)))


def test_categories_keep_their_codes():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    color = rng.choice(["blue", "green", "red"], 300)
    y = (color == "red").astype(int)
    df = pd.DataFrame({"color": pd.Categorical(color), "x": rng.normal(size=300)})
    for cls in (flc.FalcataExtraTreesClassifier, flc.FalcataRandomForestClassifier):
        model = cls(20, max_features=1.0, device="cpu").fit(df, y)
        only_red = pd.DataFrame({"color": pd.Categorical(["red"] * 5), "x": np.zeros(5)})
        np.testing.assert_array_equal(model.predict(only_red), 1)
        with pytest.raises(ValueError, match="columns"):
            model.predict(only_red[["x", "color"]])
        before = model.predict(df)
        model.predict(df.assign(x=df["x"].astype(object)))  # must not turn "x" into a category
        np.testing.assert_array_equal(model.predict(df), before)
        unseen = pd.DataFrame({"color": pd.Categorical(["pink"]), "x": [0.0]})
        assert np.isfinite(model.predict_proba(unseen)).all()


def test_random_state_types():
    X, y = load_iris(return_X_y=True)

    def fit(random_state):
        return flc.FalcataExtraTreesClassifier(5, random_state=random_state, device="cpu").fit(X, y)

    assert_same_model(fit(None), fit(None), X)
    assert_same_model(fit(np.random.RandomState(3)), fit(np.random.RandomState(3)), X)
    assert_same_model(fit(np.random.default_rng(3)), fit(np.random.default_rng(3)), X)
    state = np.random.RandomState(3)
    assert not np.array_equal(fit(state).apply(X), fit(state).apply(X))


@pytest.mark.parametrize("cls", FORESTS)
@pytest.mark.parametrize(
    "params",
    [
        {"n_estimators": 0},
        {"max_depth": 0},
        {"min_samples_split": 1},
        {"min_samples_leaf": 0},
        {"min_samples_leaf": 1.5},
        {"min_weight_fraction_leaf": 0.6},
        {"max_features": "auto"},
        {"bootstrap": False, "max_samples": 0.5},
        {"bootstrap": True, "max_samples": 0},
        {"bootstrap": True, "max_samples": 1000},
    ],
)
def test_bad_parameters_are_refused(cls, params):
    X, y = load_iris(return_X_y=True)
    if not set(params) <= set(cls().get_params()):
        pytest.skip("not a parameter of this class")
    with pytest.raises(ValueError, match=list(params)[-1]):
        cls(device="cpu", **params).fit(X, y)


@pytest.mark.parametrize("cls", EXTRA_TREES)
def test_metal_supported_or_refused(cls):
    X, y = load_iris(return_X_y=True)
    if _has_metal_predictor():
        cpu = cls(n_estimators=10, random_state=0, device="cpu").fit(X, y)
        metal = cls(n_estimators=10, random_state=0, device="metal").fit(X, y)
        auto = cls(n_estimators=10, random_state=0, device="auto").fit(X, y)
        assert_same_model(cpu, metal, X)
        assert_same_model(cpu, auto, X)
    else:
        with pytest.raises(flc.basic.FalcataError, match="without USE_METAL|no usable Metal GPU"):
            cls(device="metal").fit(X, y)


@pytest.mark.skipif(not _has_metal_predictor(), reason="needs Metal")
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("is_cls", [False, True])
def test_metal_large_node_path_bit_exact(bootstrap, is_cls):
    """Exercise the >8192-row large-node candidate path (geurts_sum_large + geurts_cand) with and without bootstrap."""
    rng = np.random.default_rng(123)
    n, p = 16000, 12
    X = rng.normal(size=(n, p)).astype(np.float32)
    sig = X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.3, size=n)
    X[rng.random((n, p)) < 0.05] = np.nan
    y = (sig > 0.0).astype(np.int32) if is_cls else sig.astype(np.float32)
    cls = flc.FalcataExtraTreesClassifier if is_cls else flc.FalcataExtraTreesRegressor
    cpu = cls(n_estimators=3, max_depth=4, max_features="sqrt", bootstrap=bootstrap, random_state=7, device="cpu").fit(
        X, y
    )
    metal = cls(
        n_estimators=3, max_depth=4, max_features="sqrt", bootstrap=bootstrap, random_state=7, device="metal"
    ).fit(X, y)
    assert_same_model(cpu, metal, X)


@pytest.mark.parametrize("cls", RANDOM_FORESTS)
def test_metal_random_forest_sklearn_rules(cls):
    X, y = load_iris(return_X_y=True)
    if "metal" not in DEVICES:
        with pytest.raises(flc.basic.FalcataError, match="USE_METAL|Metal"):
            cls(n_estimators=4, device="metal").fit(X, y)
        return
    cpu = cls(n_estimators=5, max_depth=4, random_state=7, device="cpu").fit(X, y)
    metal = cls(n_estimators=5, max_depth=4, random_state=7, device="metal").fit(X, y)
    assert_same_trees(cpu, metal)
    np.testing.assert_allclose(cpu._predict_raw(X)[0], metal._predict_raw(X)[0], rtol=1e-6, atol=1e-9)


def test_metal_random_forest_numeric_edge_cases():
    if "metal" not in DEVICES:
        pytest.skip("Metal backend not available")

    # 1. Large targets whose accumulated child sums would overflow float32 when squared.
    X_big = np.repeat(np.array([[0.0], [1.0], [2.0], [2.0]], dtype=np.float32), 2048, axis=0)
    y_big = np.repeat(np.array([0.0, 0.0, float(2**46), float(2**46)], dtype=np.float64), 2048, axis=0)
    cpu_big = flc.FalcataRandomForestRegressor(
        n_estimators=1, max_depth=2, bootstrap=False, random_state=0, device="cpu"
    ).fit(X_big, y_big)
    met_big = flc.FalcataRandomForestRegressor(
        n_estimators=1, max_depth=2, bootstrap=False, random_state=0, device="metal"
    ).fit(X_big, y_big)
    assert_same_trees(cpu_big, met_big)

    # 2. Ranger rules: fractional class weight in [0.999, 1.0) must be rejected just like CPU.
    X_cw = np.array([[0.0], [1.0]], dtype=np.float32)
    y_cw = np.array([0, 1], dtype=np.int32)
    cpu_cw = flc.FalcataRandomForestClassifier(
        n_estimators=1,
        bootstrap=False,
        rules="ranger",
        min_samples_split=2,
        class_weight={0: 0.9995, 1: 1.0},
        random_state=0,
        device="cpu",
    ).fit(X_cw, y_cw)
    met_cw = flc.FalcataRandomForestClassifier(
        n_estimators=1,
        bootstrap=False,
        rules="ranger",
        min_samples_split=2,
        class_weight={0: 0.9995, 1: 1.0},
        random_state=0,
        device="metal",
    ).fit(X_cw, y_cw)
    assert_same_trees(cpu_cw, met_cw)

    # 3. Very small positive class weights (outside float32 normal range) still split identically.
    cpu_tiny = flc.FalcataRandomForestClassifier(
        n_estimators=1,
        bootstrap=False,
        class_weight={0: 1e-60, 1: 1e-60},
        random_state=0,
        device="cpu",
    ).fit(X_cw, y_cw)
    met_tiny = flc.FalcataRandomForestClassifier(
        n_estimators=1,
        bootstrap=False,
        class_weight={0: 1e-60, 1: 1e-60},
        random_state=0,
        device="metal",
    ).fit(X_cw, y_cw)
    assert_same_trees(cpu_tiny, met_tiny)
    np.testing.assert_array_equal(cpu_tiny.predict_proba(X_cw), met_tiny.predict_proba(X_cw))

    # 4. Zero-weight rows must not alter fixed-point scaling or fitted splits on Metal.
    X_zw = np.arange(4, dtype=np.float32).reshape(-1, 1)
    y_zw = np.array([0.0, 0.0, 1.0, float(2**41)], dtype=np.float64)
    w_zw = np.array([1.0, 1.0, 1.0, 1.0])
    X_zw_pad = np.vstack([X_zw, np.zeros((8, 1), dtype=np.float32)])
    y_zw_pad = np.concatenate([y_zw, np.full(8, float(2**41))])
    w_zw_pad = np.concatenate([w_zw, np.zeros(8)])
    base = flc.FalcataRandomForestRegressor(
        n_estimators=1, max_depth=2, bootstrap=False, random_state=0, device="metal"
    ).fit(X_zw, y_zw, sample_weight=w_zw)
    padded = flc.FalcataRandomForestRegressor(
        n_estimators=1, max_depth=2, bootstrap=False, random_state=0, device="metal"
    ).fit(X_zw_pad, y_zw_pad, sample_weight=w_zw_pad)
    assert_same_trees(base, padded)

    # 5. Maxstat exact FP64 minprop boundary (91/9 split at minprop=0.09).
    X_ms = np.concatenate([np.zeros(91), np.ones(9)]).astype(np.float32).reshape(-1, 1)
    y_ms = X_ms[:, 0].astype(np.float64)
    cpu_ms = flc.FalcataRandomForestRegressor(
        n_estimators=1,
        bootstrap=False,
        rules="ranger",
        split_rule="maxstat",
        minprop=0.09,
        alpha=1.0,
        random_state=0,
        device="cpu",
    ).fit(X_ms, y_ms)
    met_ms = flc.FalcataRandomForestRegressor(
        n_estimators=1,
        bootstrap=False,
        rules="ranger",
        split_rule="maxstat",
        minprop=0.09,
        alpha=1.0,
        random_state=0,
        device="metal",
    ).fit(X_ms, y_ms)
    assert_same_trees(cpu_ms, met_ms)


def chain_problem():
    """Data on which a fully grown tree is a deep chain."""
    # the classes alternate along each column, so every split cuts off the end of a run
    n_features, run = 12, 250
    X = np.zeros((n_features * run, n_features), dtype=np.float32)
    for f in range(n_features):
        X[f * run : (f + 1) * run, f] = np.arange(1, run + 1)
    return X, np.tile([0, 1], len(X) // 2)


def depth_of(info):
    depth = np.zeros(len(info["left_child"]), dtype=int)
    for node in np.flatnonzero(info["left_child"] >= 0):  # children come after their parent
        depth[[info["left_child"][node], info["right_child"][node]]] = depth[node] + 1
    return depth.max()


@pytest.mark.parametrize("device", DEVICES)
def test_deep_extra_trees(device):
    X, y = chain_problem()
    model = flc.FalcataExtraTreesClassifier(3, max_features=None, random_state=0, device=device).fit(X, y)
    assert depth_of(model.tree_info()) > 100
    np.testing.assert_array_equal(model.predict_proba(X)[:, 1], y)
    assert_same_model(model, pickle.loads(pickle.dumps(model)), X)


@pytest.mark.parametrize("device", DEVICES)
def test_deep_random_forest(device):
    X, y = chain_problem()
    model = flc.FalcataRandomForestClassifier(2, max_features=None, bootstrap=False, device=device).fit(X, y)
    assert depth_of(model.tree_info()) > 2000
    np.testing.assert_array_equal(model.predict_proba(X)[:, 1], y)
    assert_same_model(model, pickle.loads(pickle.dumps(model)), X)
    assert model.apply(X).max() > 2000
    # the parts that visit the tree in other ways
    model = flc.FalcataRandomForestRegressor(
        8,
        max_features=None,
        importance="permutation",
        quantreg=True,
        keep_inbag=True,
        device=device,
    ).fit(X, y)
    assert depth_of(model.tree_info()) > 100
    assert np.isfinite(model.predict_quantiles(X[:50])).all()
    assert np.isfinite(model.predict(X[:50], se="infjack")[1]).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"min_samples_leaf": 4},
        {"min_samples_split": 12},
        {"min_samples_leaf": 3, "max_depth": 5},
    ],
)
def test_random_forest_grows_the_trees_of_sklearn(params, device):
    # with every feature and every row, only ties between equally good splits are free
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4)).astype(np.float32)
    signal = X[:, 0] + X[:, 1] ** 2 + rng.normal(size=200)
    # Repeated targets make pure nodes of several rows, which must not be split further. They are
    # multiples of 1/8, whose sums are exact: scikit-learn's rounding splits some pure nodes of others.
    repeated = np.round(np.repeat(np.sort(signal)[::20], 20)[stats.rankdata(signal).astype(int) - 1] * 8) / 8
    fully_grown = not params
    params = {**params, "max_features": None, "bootstrap": False}
    for y in (signal, repeated) if fully_grown else (signal,):
        ours = flc.FalcataRandomForestRegressor(1, **params, device=device).fit(X, y)
        theirs = RandomForestRegressor(1, **params, random_state=0).fit(X, y)
        tree = theirs.estimators_[0].tree_
        assert len(ours.tree_info()["left_child"]) == tree.node_count
        np.testing.assert_allclose(ours.predict(X), theirs.predict(X), rtol=1e-5, atol=1e-5)
        if y is signal:
            assert depth_of(ours.tree_info()) == tree.max_depth
            # features that split a small node equally well are ties, which can go to different features
            np.testing.assert_allclose(ours.feature_importances_, theirs.feature_importances_, atol=0.05)
    for y in (np.zeros(200, dtype=int), (signal > 0).astype(int)):
        ours = flc.FalcataRandomForestClassifier(1, **params, device=device).fit(X, y)
        info = ours.tree_info()
        pure = info["prediction"].max(axis=1) == 1
        assert (info["left_child"][pure] < 0).all()
        if y.max() == 0:
            assert len(pure) == 1
        elif params.get("min_samples_leaf", 1) == 1 and "min_samples_split" not in params:
            assert pure[info["left_child"] < 0].all()


@pytest.mark.parametrize("device", DEVICES)
def test_random_forest_thresholds_as_sklearn(device):
    # The root sees the values 0, 1, 2 and 10, its children only some of them: thresholds lie in the middle of the
    # neighbouring values of the node, not next to the lower one.
    X = np.array([[0, 0], [2, 0], [10, 0], [1, 1], [1, 1]], dtype=np.float32)
    y = np.array([0.0, 1.0, 1.0, 9.0, 9.0])
    params = {"max_features": None, "bootstrap": False}
    ours = flc.FalcataRandomForestRegressor(1, **params, device=device).fit(X, y)
    theirs = RandomForestRegressor(1, **params, random_state=0).fit(X, y)
    grid = np.array([[a, b] for a in np.arange(-1, 12, 0.5) for b in (0, 1)], dtype=np.float32)
    np.testing.assert_array_equal(ours.predict(grid), theirs.predict(grid))
    # present against missing: any value goes with the present ones, also one above those of the training data
    X = np.array([[1.0], [2.0], [3.0], [np.nan], [np.nan]])
    y = np.array([5.0, 5.0, 5.0, 0.0, 0.0])
    ours = flc.FalcataRandomForestRegressor(1, **params, device=device).fit(X, y)
    np.testing.assert_array_equal(ours.predict([[-9.0], [2.5], [99.0], [np.nan]]), [5, 5, 5, 0])


@pytest.mark.parametrize("device", DEVICES)
def test_random_forest_sends_missing_values_as_sklearn(device):
    # without missing values in fit, one met later follows the child with more rows
    rng = np.random.default_rng(0)
    X = rng.normal(size=(250, 3)).astype(np.float32)
    y = X[:, 0] + X[:, 1] ** 2 + rng.normal(size=250)
    params = {"max_features": None, "bootstrap": False, "min_samples_leaf": 5}
    ours = flc.FalcataRandomForestRegressor(1, **params, device=device).fit(X, y)
    theirs = RandomForestRegressor(1, **params, random_state=0).fit(X, y)
    np.testing.assert_allclose(ours.predict(X), theirs.predict(X), rtol=1e-5)
    if tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (
        1,
        4,
    ):  # older ones refuse missing values
        X[rng.random(X.shape) < 0.3] = np.nan
        np.testing.assert_allclose(ours.predict(X), theirs.predict(X), rtol=1e-5)
    # so does a category that was not seen in fit
    X = np.repeat([[0.0], [1.0], [2.0]], [60, 20, 5], axis=0)
    model = flc.FalcataRandomForestRegressor(
        5, categorical_features=[0], respect_unordered_factors="order", device=device
    )
    model.fit(X, np.repeat([0.0, 5.0, 10.0], [60, 20, 5]))
    np.testing.assert_array_equal(model.predict([[9.0]]), [0.0])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bootstrap", [False, True])
def test_random_forest_weight_of_zero_leaves_rows_out(device, bootstrap):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 3)).astype(np.float32)
    y = rng.integers(0, 3, 2000)
    X[y == 0] *= 100  # these rows would take most of the bins
    params = {
        "n_estimators": 4,
        "min_samples_leaf": 5,
        "bootstrap": bootstrap,
        "device": device,
    }
    params["max_samples"] = 1000 if bootstrap else None  # by default, as many draws as X has rows
    by_class = flc.FalcataRandomForestClassifier(**params, class_weight={0: 0.0}).fit(X, y)
    by_row = flc.FalcataRandomForestClassifier(**params).fit(X, y, sample_weight=(y > 0).astype(float))
    without = flc.FalcataRandomForestClassifier(**params).fit(X[y > 0], y[y > 0])
    assert (by_class.predict_proba(X)[:, 0] == 0).all()
    np.testing.assert_array_equal(by_class.predict_proba(X), by_row.predict_proba(X))
    np.testing.assert_array_equal(by_class.predict_proba(X)[:, 1:], without.predict_proba(X))
    for t in range(4):
        info = by_class.tree_info(t)
        assert info["leaf_count"][info["left_child"] < 0].min() >= 5


@pytest.mark.parametrize("device", DEVICES)
def test_random_forest_rows_left_out_have_no_other_effect(device):
    params = {
        "n_estimators": 1,
        "bootstrap": False,
        "max_features": None,
        "device": device,
    }
    # a huge target must not cost the others their precision
    X = np.arange(4.0).reshape(-1, 1)
    model = flc.FalcataRandomForestRegressor(**params, max_depth=1).fit(X, [0, 0, 1, 1e20], sample_weight=[1, 1, 1, 0])
    np.testing.assert_array_equal(model.predict(X), [0, 0, 1, 1])
    # balanced classes count only the rows that take part
    model = flc.FalcataRandomForestClassifier(**params, class_weight="balanced")
    model.fit(np.zeros((3, 1)), [0, 0, 1], sample_weight=[1, 0, 1])
    np.testing.assert_allclose(model.predict_proba([[0.0]]), [[0.5, 0.5]])


@pytest.mark.parametrize("split_rule", ["variance", "geurts"])
def test_scale_of_drawing_weights_does_not_matter(split_rule):
    X, y = load_diabetes(return_X_y=True)
    weight = np.random.default_rng(0).integers(1, 9, len(y)).astype(float)
    a, b = (
        flc.FalcataRandomForestRegressor(3, split_rule=split_rule, device="cpu").fit(X, y, sample_weight=w).predict(X)
        for w in (weight, weight * 2.0**-50)
    )
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("device", DEVICES)
def test_random_forest_categories_used_as_numbers(device):
    # with respect_unordered_factors="ignore", category codes are split like numbers, also by nodes without some of them
    rng = np.random.default_rng(0)
    X = np.c_[rng.integers(0, 40, 800) * 3 - 20, rng.normal(size=800)]
    y = X[:, 0] % 7 + X[:, 1]
    X[rng.random(800) < 0.1, 0] = np.nan
    numbers, categories = (
        flc.FalcataRandomForestRegressor(
            20, max_features=1, categorical_features=features, respect_unordered_factors="ignore", device=device
        ).fit(X, y)
        for features in (None, [0])
    )
    np.testing.assert_array_equal(numbers.apply(X), categories.apply(X))
    np.testing.assert_array_equal(numbers.oob_predictions_, categories.oob_predictions_)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(categories)).predict(X), categories.predict(X))


def test_random_forest_has_no_limit_on_leaves():
    # a node is split or not whatever the others do, so the order of growth does not matter
    for cls in (flc.FalcataRandomForestClassifier, flc.FalcataRandomForestRegressor):
        assert not {"max_leaf_nodes", "num_leaves"} & set(cls().get_params())


@pytest.mark.parametrize("gpu", [d for d in ("cuda", "metal") if d in DEVICES])
@pytest.mark.parametrize("max_features", [None, "sqrt", 1])
@pytest.mark.parametrize("n_classes", [0, 2, 5, 40])
@pytest.mark.parametrize("kwargs", [{}, {"split_rule": "extratrees"}])
def test_random_forest_grows_the_same_trees_on_cpu_and_gpu(gpu, kwargs, n_classes, max_features):
    rng = np.random.default_rng(n_classes)
    X = rng.normal(size=(3000, 12)).astype(np.float32)
    X[:, :5] = np.round(X[:, :5])
    X[:, 5:8] *= rng.random((3000, 3)) < 0.02  # constant in most nodes
    X[rng.random(3000) < 0.1, 8] = np.nan
    y = X[:, 0] + X[:, -1] + rng.normal(size=3000)
    cls = flc.FalcataRandomForestRegressor
    if n_classes:
        cls = flc.FalcataRandomForestClassifier
        y = (stats.rankdata(y) - 1).astype(int) * n_classes // 3000
    cpu, other = (cls(5, max_features=max_features, **kwargs, device=device).fit(X, y) for device in ("cpu", gpu))
    if gpu == "cuda":
        assert other.used_cuda_
    assert_same_trees(cpu, other)
    if n_classes:  # whole numbers of rows, so there is no rounding
        np.testing.assert_array_equal(cpu._predict_raw(X)[0], other._predict_raw(X)[0])
    np.testing.assert_allclose(cpu._predict_raw(X)[0], other._predict_raw(X)[0], rtol=1e-6, atol=1e-9)


def deep_random_forest(p, device, n_trees=100):
    """Trees whose nodes split on the feature they draw: the columns are equal, so every feature splits as well."""
    X = np.repeat(np.arange(200.0)[:, None], p, axis=1)
    params = {
        "max_features": 1,
        "bootstrap": False,
        "random_state": 7,
        "device": device,
    }
    return flc.FalcataRandomForestClassifier(n_trees, **params).fit(X, np.arange(200) % 2)


def split_features_by_path(info):
    features, nodes = {}, [(0, ())]
    while nodes:
        node, path = nodes.pop()
        if info["left_child"][node] >= 0:
            features[path] = info["split_feature"][node]
            nodes += [
                (info["left_child"][node], (*path, 0)),
                (info["right_child"][node], (*path, 1)),
            ]
    return features


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("p", [2, 3, 5, 16, 17, 33])
def test_random_forest_draws_are_uniform_and_independent(p, device):
    model = deep_random_forest(p, device)
    trees = [split_features_by_path(model.tree_info(t)) for t in range(100)]
    X = np.repeat(np.arange(128.0)[:, None], p, axis=1)  # for a tree in which siblings split
    params = {
        "max_features": 1,
        "bootstrap": False,
        "random_state": 7,
        "device": device,
    }
    model = flc.FalcataRandomForestRegressor(100, **params).fit(X, X[:, 0])
    balanced = [split_features_by_path(model.tree_info(t)) for t in range(100)]
    # no node is in two pairs of one kind, so the pairs are independent if the draws are
    drawn = {
        "all": [(f,) for tree in trees for f in tree.values()],
        "deep": [(f,) for tree in trees for path, f in tree.items() if len(path) > 64],
        "parent": [(tree[k[:-1]], f) for tree in trees for k, f in tree.items() if len(k) % 2 == 1],
        "grandparent": [(tree[k[:-2]], f) for tree in trees for k, f in tree.items() if len(k) % 4 > 1],
        "sibling": [
            (f, t[(*k[:-1], 1)]) for t in balanced for k, f in t.items() if k[-1:] == (0,) and (*k[:-1], 1) in t
        ],
        "next tree": [(a[k], b[k]) for a, b in zip(trees[::2], trees[1::2], strict=True) for k in a.keys() & b.keys()],
    }
    for name, draws in drawn.items():
        counts = np.zeros((p,) * len(draws[0]))
        assert len(draws) >= 4 * counts.size, name
        np.add.at(counts, tuple(np.transpose(draws)), 1)
        assert stats.chisquare(counts.ravel()).pvalue > 1e-4, name


@pytest.mark.parametrize("device", DEVICES)
def test_random_forest_cut_points_are_uniform_and_independent(device):
    params = {
        "split_rule": "extratrees",
        "bootstrap": False,
        "random_state": 7,
        "device": device,
    }
    # one feature with ten values: the nine cuts are equally likely
    x = np.arange(10.0)
    model = flc.FalcataRandomForestRegressor(5000, max_depth=1, **params).fit(x[:, None], x)
    cuts = [int(model.tree_info(t)["split_threshold"][0]) for t in range(5000)]
    assert stats.chisquare(np.bincount(cuts, minlength=9)).pvalue > 1e-4
    # with two draws per feature, the cut nearer to the middle wins
    model = flc.FalcataRandomForestRegressor(5000, max_depth=1, num_random_splits=2, **params).fit(x[:, None], x)
    off = [abs(int(model.tree_info(t)["split_threshold"][0]) - 4) for t in range(5000)]
    farther = np.array([9, 8, 6, 4, 2, 0]) / 9  # probability that a cut is at least 0, 1, ... off the middle
    assert stats.chisquare(np.bincount(off, minlength=5), 5000 * -np.diff(farther**2)).pvalue > 1e-4
    # the cut of a child does not depend on that of its parent
    x = np.arange(200.0)
    model = flc.FalcataRandomForestRegressor(3000, max_depth=2, **params).fit(x[:, None], x)
    parent, left, right = [], [], []
    for t in range(3000):
        info = model.tree_info(t)
        root, a, b = (np.floor(info["split_threshold"][n]) for n in (0, info["left_child"][0], info["right_child"][0]))
        if 20 <= root < 180:
            parent.append(root)
            left.append(a / root)
            right.append((b - root) / (199 - root))
    for u, v in ((parent, left), (parent, right), (left, right)):
        assert stats.spearmanr(u, v).pvalue > 1e-4


@pytest.mark.parametrize("gpu", [d for d in ("cuda", "metal") if d in DEVICES])
def test_random_forest_draws_the_same_on_cpu_and_gpu_in_deep_trees(gpu):
    cpu, other = (deep_random_forest(5, device) for device in ("cpu", gpu))
    assert max(depth_of(cpu.tree_info(t)) for t in range(100)) > 64
    assert_same_trees(cpu, other)


@pytest.mark.parametrize("device", DEVICES)
def test_random_forest_draws_on_only_until_a_feature_varies(device):
    # One of 30 features separates the classes, one is noise and the others are constant. Drawing one feature at a time,
    # the first of the two that comes up is used, not the better one.
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    X = np.zeros((200, 30), dtype=np.float32)
    X[:, 7] = y
    X[:, 19] = rng.integers(0, 2, 200)
    model = flc.FalcataRandomForestClassifier(600, max_features=1, max_depth=1, device=device).fit(X, y)
    roots = np.array([model.tree_info(t)["split_feature"][0] for t in range(600)])
    assert set(roots) == {7, 19}
    assert 0.4 < np.mean(roots == 7) < 0.6


@pytest.mark.parametrize("device", DEVICES)
def test_random_forest_out_of_bag_results_use_the_thresholds(device):
    # small nodes leave wide gaps between bins, in which out-of-bag rows fall on either side of the threshold
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 2)).astype(np.float32)
    y = X[:, 0] + rng.normal(size=150)
    model = flc.FalcataRandomForestRegressor(30, keep_inbag=True, device=device).fit(X, y)
    leaves = model.apply(X)
    values = np.stack([model.tree_info(t)["prediction"][leaves[:, t]] for t in range(30)], axis=1)
    out = model.inbag_counts_ == 0
    assert out.any(axis=1).all()
    np.testing.assert_allclose(model.oob_predictions_, (values * out).sum(axis=1) / out.sum(axis=1), rtol=1e-6)


def test_ranger_rules_refuse_extra_trees_options():
    X, y = load_iris(return_X_y=True)
    forest = flc.FalcataRandomForestClassifier(2, rules="ranger", device="cpu")
    original = forest._fit_core
    forest._fit_core = lambda *a, **k: original(*a, **{**k, "min_bucket": 5})
    with pytest.raises(flc.basic.FalcataError, match="need sklearn_rules or split_rule=geurts"):
        forest.fit(X, y)
    for split_rule in ("gini", "geurts"):
        forest = flc.FalcataRandomForestClassifier(2, device="cpu")
        original = forest._fit_core
        changed = {
            "split_rule": split_rule,
            "num_draws": 0,
            "sample_fraction": [0.5, 0.5, 0.5],
        }
        forest._fit_core = lambda *a, original=original, changed=changed, **k: original(*a, **{**k, **changed})
        with pytest.raises(flc.basic.FalcataError, match="sample fraction per class"):
            forest.fit(X, y)


def test_ranger_is_callable_after_the_estimators_were_imported():
    X, y = load_diabetes(return_X_y=True)
    assert flc.FalcataRandomForestRegressor is not None
    model = flc.ranger(X, y, num_trees=2, device="cpu")
    assert isinstance(model, flc.FalcataRandomForestRegressor)
    every = [flc.ranger(X, y, num_trees=2, mtry=m, device="cpu").predict(X) for m in ("all", X.shape[1])]
    np.testing.assert_array_equal(*every)


@pytest.mark.parametrize("device", DEVICES)
def test_weights_at_the_edges(device):
    def tree(X, y, w, cls=flc.FalcataExtraTreesRegressor, **params):
        X = np.asarray(X, dtype=float).reshape(len(y), -1)
        return cls(1, device=device, **params).fit(X, y, sample_weight=w)

    # leaves of tiny weights keep their weighted mean
    model = tree([0, 0, 1, 1, 1], [100, 100, 0, 1, 2], [1, 1, 1e-6, 1e-6, 1e-6])
    np.testing.assert_allclose(model.predict([[0.0], [1.0]]), [100, 1], atol=1e-3)
    model = tree([0, 0, 1, 1, 1], [100, 100, 0, 1, 2], [1, 1, 1e-12, 1e-12, 1e-12])
    np.testing.assert_allclose(model.predict([[0.0], [1.0]]), [100, 1], atol=1e-3)
    # a child with exactly the minimum weight is allowed
    model = tree([0, 0, 1], [0, 0, 1], [1, 2, 3], min_weight_fraction_leaf=0.5)
    np.testing.assert_allclose(model.predict([[0.0], [1.0]]), [0, 1], atol=1e-6)
    # rows of weight 0 do not take part in the binning
    X, y, w = np.arange(6.0)[:, None], np.arange(6.0), np.array([1, 1, 1, 0, 0, 0])
    full = tree(X, y, w, max_bin=2, random_state=1)
    assert len(full.tree_info()["left_child"]) > 1
    np.testing.assert_allclose(full.predict(X), tree(X[:3], y[:3], None, max_bin=2, random_state=1).predict(X))
    # balanced class weights count the sample weights
    model = tree(
        np.zeros(4),
        [0, 0, 1, 1],
        [1, 1, 3, 3],
        cls=flc.FalcataExtraTreesClassifier,
        class_weight="balanced",
    )
    np.testing.assert_allclose(model.predict_proba([[0.0]]), [[0.5, 0.5]], atol=1e-6)
    model = tree(
        np.zeros(4),
        [0, 0, 1, 1],
        [1e-50, 1e-50, 1, 1],
        cls=flc.FalcataExtraTreesClassifier,
        class_weight="balanced",
    )
    np.testing.assert_allclose(model.predict_proba([[0.0]]), [[0.5, 0.5]], atol=1e-6)
    # huge weights
    model = tree([0, 1, 2, 3], [0, 2, 4, 6], [1e308] * 4)
    np.testing.assert_allclose(model.feature_importances_, [1.0])
    # a tiny weight is not zero
    model = tree([0, 1], [1, 2], [1, 1e-50])
    np.testing.assert_allclose(model.predict([[0.0], [1.0]]), [1, 2])
    with pytest.raises(flc.basic.FalcataError, match="class weights must be finite"):
        tree(
            [0, 1],
            [0, 1],
            None,
            cls=flc.FalcataExtraTreesClassifier,
            class_weight={0: np.nan},
        )
    # a leaf of small weights far from the global mean
    n = 20000
    X = np.repeat([0.0, 1.0], [n, 2])
    y = np.append(np.tile([0.0, 1e6], n // 2), [10.0, 11.0])
    model = tree(X, y, np.repeat([1.0, 1e-8], [n, 2]))
    np.testing.assert_allclose(model.predict([[1.0]]), [10.5], atol=1e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_small_gains_under_a_large_one_are_found(device):
    X = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], dtype=float)
    for scale in (1e5, 5e6):
        y = scale * X[:, 0] + X[:, 1]
        model = flc.FalcataExtraTreesRegressor(50, max_depth=2, device=device).fit(X, y)
        np.testing.assert_allclose(model.predict(X), y, atol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_max_samples_counts_draws(device):
    X, y = np.arange(10.0)[:, None], np.arange(10.0)
    w = np.array([1.0] * 5 + [0.0] * 5)
    for max_samples, weight, expected in (
        (4, w, 4),
        (0.4, w, 2),
        (0.55, None, 5),
        (None, w, 10),
        (4, None, 4),
        (None, None, 10),
    ):
        for cls in (flc.FalcataExtraTreesRegressor, flc.FalcataRandomForestRegressor):
            model = cls(3, bootstrap=True, max_samples=max_samples, device=device).fit(X, y, sample_weight=weight)
            assert [model.tree_info(t)["leaf_count"][0] for t in range(3)] == [expected] * 3
    # a class of weight 0 cannot be drawn either
    model = flc.FalcataExtraTreesClassifier(3, bootstrap=True, max_samples=4, class_weight={1: 0.0}, device=device).fit(
        X, (y >= 5).astype(int)
    )
    assert [model.tree_info(t)["leaf_count"][0] for t in range(3)] == [4] * 3
    # the in-bag counts have 16 bits
    n = 70000
    with pytest.raises(flc.basic.FalcataError, match="a single row would be drawn"):
        flc.FalcataExtraTreesRegressor(1, bootstrap=True, device=device).fit(
            np.zeros((n, 1)), np.arange(n), sample_weight=np.arange(n) == 5
        )


@pytest.mark.parametrize("device", DEVICES)
def test_geurts_rule_in_ranger(device):
    X, y = load_diabetes(return_X_y=True)
    weights = np.ones(len(y))
    weights[::4] = 0
    model = flc.ranger(
        X,
        y,
        splitrule="geurts",
        num_trees=20,
        replace=False,
        case_weights=weights,
        holdout=True,
        importance="permutation",
        device=device,
    )
    held_out = weights == 0
    np.testing.assert_allclose(model.oob_predictions_[held_out], model.predict(X[held_out]))
    assert np.isnan(model.oob_predictions_[~held_out]).all()
    assert np.isfinite(model.oob_prediction_error_)
    assert model.variable_importance_.max() > 0

    # held-out rows are compared with the threshold, not with the bins of the training rows
    X, y = np.array([[0.0], [1.0], [0.1], [0.4]]), np.array([0.0, 1.0, 0.0, 1.0])
    models = [
        flc.ranger(
            X,
            y,
            splitrule="geurts",
            num_trees=1,
            min_node_size=2,
            replace=False,
            case_weights=np.array([1.0, 1.0, 0.0, 0.0]),
            holdout=True,
            importance="permutation",
            seed=seed,
            device=device,
        )
        for seed in range(30)
    ]
    for model in models:
        separated = 0.1 <= model.tree_info()["split_threshold"][0] < 0.4
        assert model.oob_prediction_error_ == (0.0 if separated else 0.5)
        if not separated:
            assert model.variable_importance_[0] == 0
    assert max(model.variable_importance_[0] for model in models) > 0

    # more categories than bins: training and prediction agree
    codes = np.repeat(np.arange(3.0), 10)[:, None]
    model = flc.FalcataRandomForestRegressor(
        20,
        split_rule="geurts",
        bootstrap=False,
        max_bin=2,
        categorical_features=[0],
        device=device,
    ).fit(codes, codes.ravel())
    info = model.tree_info()
    leaves = model.apply(codes)[:, 0]
    for leaf in np.unique(leaves):
        assert abs(codes[leaves == leaf].mean() - info["prediction"][leaf]) < 1e-6


@pytest.mark.parametrize("cls", FORESTS)
def test_failed_refit_leaves_no_forest(cls):
    X, y = load_iris(return_X_y=True)
    model = cls(2, device="cpu").fit(X[:, :1], y)
    with pytest.raises(ValueError, match="rows"):
        model.fit(X[:, :2], y[:-1])
    with pytest.raises(flc.compat.FalcataNotFittedError, match="not fitted"):
        model.predict(X[:, :2])


def test_forests_without_sklearn():
    code = """
import sys
sys.modules["sklearn"] = None
import numpy as np
import falcata as flc
assert not flc.compat.SKLEARN_INSTALLED
rng = np.random.default_rng(0)
X = rng.normal(size=(100, 3)); y = (X[:, 0] > 0).astype(int)
for cls in (flc.FalcataExtraTreesClassifier, flc.FalcataRandomForestClassifier,
            flc.FalcataExtraTreesRegressor, flc.FalcataRandomForestRegressor):
    model = cls(n_estimators=10, device="cpu").fit(X, y)
    assert np.mean((model.predict(X) > 0.5) == y) > 0.9
    for bad in (X[:, 0], X[:, :2], X * np.inf, X + 1j):
        try:
            model.predict(bad)
        except ValueError:
            continue
        raise AssertionError("bad input was accepted")
"""
    subprocess.run([sys.executable, "-W", "ignore", "-c", code], check=True)


@pytest.mark.parametrize("cls", FORESTS)
@pytest.mark.parametrize("max_features", [1, "sqrt", 1.0])
def test_known_constant_onehot_and_missing(cls, max_features):
    """Wide one-hot features with constant and NaN columns: audit trees and verify CPU/CUDA/thread parity."""
    rng = np.random.default_rng(1324)
    n_rows, n_cols = 250, 180
    X = np.zeros((n_rows, n_cols), dtype=np.float32)
    cols = rng.integers(0, n_cols, size=(n_rows, 3))
    X[np.repeat(np.arange(n_rows), 3), cols.ravel()] = 1.0
    X[:, :15] = 0.0  # globally constant
    X[:, 15:20] = np.nan  # all missing
    X[::5, 20:25] = np.nan  # single value + missing
    X[rng.random(X.shape) < 0.02] = np.nan
    is_clf = cls in (flc.FalcataExtraTreesClassifier, flc.FalcataRandomForestClassifier)
    signal = X[:, 25:55]
    signal_sum = np.nan_to_num(signal, nan=0.0).sum(axis=1)
    y = (
        ((signal_sum > 0.5).astype(np.int32) + (rng.integers(0, 2, size=n_rows))) % 3
        if is_clf
        else (signal_sum + rng.normal(0.0, 0.3, size=n_rows)).astype(np.float32)
    )
    is_rf = cls in RANDOM_FORESTS
    n_classes = 3 if is_clf else None
    mtry = _resolve_max_features(max_features, n_cols)

    models = {}
    for device in DEVICES:
        model = cls(
            n_estimators=4,
            max_features=max_features,
            bootstrap=False,
            random_state=17,
            n_jobs=4,
            device=device,
        ).fit(X, y)
        models[device] = model
        for t in range(model._num_trees_fit):
            audit_tree(
                model.tree_info(t),
                X,
                y,
                np.ones(n_rows, dtype=np.int64),
                np.ones(n_rows, dtype=np.float64),
                n_classes,
                mtry=mtry,
                min_split=2,
                min_leaf=1,
                min_weight=0.0,
                max_depth=None,
                best=is_rf,
            )

    # Single-thread vs multi-thread CPU must be bit-identical.
    cpu_1 = cls(
        n_estimators=4,
        max_features=max_features,
        bootstrap=False,
        random_state=17,
        n_jobs=1,
        device="cpu",
    ).fit(X, y)
    assert_same_model(cpu_1, models["cpu"], X)

    # Extra-Trees must be bit-identical across CPU and CUDA.
    if not is_rf and "cuda" in models:
        assert_same_model(models["cpu"], models["cuda"], X)


@pytest.mark.skipif("cuda" not in DEVICES, reason="CUDA not enabled")
@pytest.mark.parametrize("n_rows", [31, 32, 33, 63, 64, 65, 200])
def test_cuda_small_subtree_boundaries(n_rows):
    """Exercise CUDA warp-32 / warp-64 small-subtree grower boundaries and large->small handoff."""
    rng = np.random.default_rng(1355 + n_rows)
    X_bin = rng.integers(0, 2, size=(n_rows, 4)).astype(np.float32)
    X_num = rng.normal(size=(n_rows, 4)).astype(np.float32)
    X = np.hstack([X_bin, X_num])
    X[rng.random(X.shape) < 0.08] = np.nan
    y_reg = (1.5 * X_bin[:, 0] - 0.7 * np.nan_to_num(X_num[:, 0]) + 0.3 * np.nan_to_num(X_num[:, 1])).astype(np.float64)
    y_cls = np.digitize(y_reg, np.quantile(y_reg, [0.25, 0.5, 0.75])).astype(int)

    def _fit_with_inbag(model, X_in, y_in):
        original = model._fit_core
        model._fit_core = lambda *a, original=original, **k: original(*a, **{**k, "keep_inbag": True})
        model.fit(X_in, y_in)
        del model._fit_core
        return model

    for min_leaf, min_wf in ((1, 0.0), (3, 0.05)):
        reg_gpu1 = _fit_with_inbag(
            flc.FalcataRandomForestRegressor(
                4,
                max_features="sqrt",
                min_samples_leaf=min_leaf,
                min_weight_fraction_leaf=min_wf,
                bootstrap=True,
                random_state=7,
                device="cuda",
            ),
            X,
            y_reg,
        )
        reg_gpu2 = flc.FalcataRandomForestRegressor(
            4,
            max_features="sqrt",
            min_samples_leaf=min_leaf,
            min_weight_fraction_leaf=min_wf,
            bootstrap=True,
            random_state=7,
            device="cuda",
        ).fit(X, y_reg)
        reg_cpu = flc.FalcataRandomForestRegressor(
            4,
            max_features="sqrt",
            min_samples_leaf=min_leaf,
            min_weight_fraction_leaf=min_wf,
            bootstrap=True,
            random_state=7,
            device="cpu",
        ).fit(X, y_reg)
        np.testing.assert_array_equal(reg_gpu1.predict(X), reg_gpu2.predict(X))
        np.testing.assert_allclose(reg_gpu1.predict(X), reg_cpu.predict(X), rtol=1e-4, atol=1e-4)
        for t in range(4):
            audit_tree(
                reg_gpu1.tree_info(t),
                X,
                y_reg,
                reg_gpu1.inbag_counts_[:, t].astype(np.int64),
                np.ones(n_rows),
                None,
                mtry=int(np.sqrt(X.shape[1])),
                min_split=2,
                min_leaf=min_leaf,
                min_weight=min_wf,
                max_depth=None,
                best=True,
            )

        cls_gpu1 = _fit_with_inbag(
            flc.FalcataRandomForestClassifier(
                4,
                max_features="sqrt",
                min_samples_leaf=min_leaf,
                min_weight_fraction_leaf=min_wf,
                class_weight="balanced",
                bootstrap=True,
                random_state=11,
                device="cuda",
            ),
            X,
            y_cls,
        )
        cls_gpu2 = flc.FalcataRandomForestClassifier(
            4,
            max_features="sqrt",
            min_samples_leaf=min_leaf,
            min_weight_fraction_leaf=min_wf,
            class_weight="balanced",
            bootstrap=True,
            random_state=11,
            device="cuda",
        ).fit(X, y_cls)
        cls_cpu = flc.FalcataRandomForestClassifier(
            4,
            max_features="sqrt",
            min_samples_leaf=min_leaf,
            min_weight_fraction_leaf=min_wf,
            class_weight="balanced",
            bootstrap=True,
            random_state=11,
            device="cpu",
        ).fit(X, y_cls)
        np.testing.assert_array_equal(cls_gpu1.predict_proba(X), cls_gpu2.predict_proba(X))
        np.testing.assert_allclose(cls_gpu1.predict_proba(X), cls_cpu.predict_proba(X), rtol=1e-4, atol=1e-4)
        counts = np.bincount(y_cls, minlength=4)
        cw = np.where(counts > 0, n_rows / (4.0 * np.maximum(counts, 1)), 0.0)
        for t in range(4):
            audit_tree(
                cls_gpu1.tree_info(t),
                X,
                y_cls,
                cls_gpu1.inbag_counts_[:, t].astype(np.int64),
                cw[y_cls],
                4,
                mtry=int(np.sqrt(X.shape[1])),
                min_split=2,
                min_leaf=min_leaf,
                min_weight=min_wf,
                max_depth=None,
                best=True,
            )
