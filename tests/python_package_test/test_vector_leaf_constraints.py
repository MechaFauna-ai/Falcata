"""Monotone and interaction constraints on vector leaves.

The expected trees come from the brute-force learner of ``test_vector_leaf_regularization``.
"""

from collections import Counter

import numpy as np
import pytest

import falcata as flc

from .test_vector_leaf_regularization import (
    DEFAULTS,
    DEVICES,
    IS_CUDA,
    _find_split,
    _mask_by_feature,
    _Node,
    _output,
    _root_key,
    _rows_below,
    _split_node,
    _try_monotone_split,
    _wrong_order,
    assert_same_structure,
    check_against_reference,
    leaves_per_tree,
    make_data,
    to_classes,
    train,
)

MONOTONE = [1, -1, 0, 1, 0]
GROUPS = [[0, 1], [1, 2, 3], [4]]
OPTIONS = {
    "plain": {},
    "l1": {"lambda_l1": 5.0},
    "smooth": {"path_smooth": 25.0},
    "max_delta": {"max_delta_step": 1.0, "min_gain_to_split": 1e-3},
    "extra": {"extra_trees": True},
    "bynode": {"feature_fraction_bynode": 0.5},
    "prune": {"post_prune_gamma": 12.0},
}


def assert_monotone(booster, X, constraints, must_move=True, **kwargs):
    """Every raw output moves in the constrained direction over the whole range of the feature."""
    moved = False
    for f, direction in enumerate(constraints):
        if direction == 0:
            continue
        values = np.unique(X[~np.isnan(X[:, f]), f])
        values = values[:: max(1, len(values) // 25)]
        curves = []
        for v in values:
            Z = X.copy()
            Z[:, f] = v
            curves.append(booster.predict(Z, raw_score=True, **kwargs))
        steps = np.diff(np.stack(curves), axis=0) * direction
        assert steps.min() >= -1e-12
        moved |= steps.max() > 1e-6
    assert moved or not must_move


def branches(booster):
    def walk(node, seen):
        if "split_feature" not in node:
            yield seen
            return
        for side in ("left_child", "right_child"):
            yield from walk(node[side], seen | {node["split_feature"]})

    for tree in booster.dump_model()["tree_info"]:
        yield from walk(tree["tree_structure"], frozenset())


def assert_interactions(booster, groups):
    used = list(branches(booster))
    assert max(len(b) for b in used) > 1
    assert all(any(b <= set(g) for g in groups) for b in used)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(OPTIONS))
def test_monotone_trees_match_brute_force_reference(name, device):
    params = {**OPTIONS[name], "monotone_constraints": MONOTONE, "num_leaves": 12}
    bst = check_against_reference(device, 3, params)
    X, _ = make_data(3)
    assert_monotone(bst, X, MONOTONE)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("penalty", [0.5, 1.5, 3.0])
def test_monotone_penalty_matches_brute_force_reference(penalty, device):
    params = {
        "monotone_constraints": MONOTONE,
        "monotone_penalty": penalty,
        "num_leaves": 12,
    }
    check_against_reference(device, 4, params)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("num_cats", [3, 9], ids=["onehot", "sorted"])
def test_monotone_with_categorical_features(num_cats, device):
    params = {
        "monotone_constraints": [1, 0, -1, 0, 1],
        "num_leaves": 10,
        "min_data_per_group": 10,
        "cat_smooth": 5.0,
    }
    check_against_reference(device, 5, params, cat=(1, 3), num_cats=num_cats)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["plain", "smooth", "extra", "bynode"])
def test_interaction_constraints_match_brute_force_reference(name, device):
    params = {**OPTIONS[name], "interaction_constraints": GROUPS, "num_leaves": 12}
    assert_interactions(check_against_reference(device, 6, params), GROUPS)


@pytest.mark.parametrize("device", DEVICES)
def test_both_constraints_match_brute_force_reference(device):
    params = {
        "interaction_constraints": GROUPS,
        "monotone_constraints": MONOTONE,
        "num_leaves": 12,
        "lambda_l1": 1.0,
    }
    bst = check_against_reference(device, 9, params, cat=(2,), num_cats=6)
    assert_interactions(bst, GROUPS)


def _constrained_case(seed):
    rng = np.random.default_rng(20_000 + seed)
    num_features = int(rng.integers(2, 8))

    def pick(*values):
        return values[rng.integers(len(values))]

    params = {
        "num_leaves": int(pick(4, 8, 16)),
        "max_depth": int(pick(-1, -1, 4)),
        "min_data_in_leaf": int(pick(10, 20)),
        "lambda_l1": pick(0.0, 0.0, 5.0),
        "lambda_l2": pick(0.0, 5.0),
        "path_smooth": pick(0.0, 0.0, 10.0),
        "extra_trees": bool(rng.integers(4) == 0),
        "feature_fraction_bynode": pick(1.0, 1.0, 0.6),
        "post_prune_gamma": pick(0.0, 0.0, 5.0),
        "learning_rate": pick(0.1, 0.5),
        "min_data_per_group": 10,
    }
    if rng.random() < 0.75:
        params["monotone_constraints"] = [int(v) for v in rng.integers(-1, 2, size=num_features)]
        params["monotone_penalty"] = pick(0.0, 0.0, 0.7, 2.0)
    if rng.random() < 0.5 or not any(params.get("monotone_constraints", ())):
        groups = [[f for f in range(num_features) if rng.random() < 0.5] for _ in range(int(rng.integers(1, 4)))]
        params["interaction_constraints"] = [g for g in groups if g] or [[0]]
    cat = tuple(f for f in range(num_features) if rng.random() < 0.2)
    if "monotone_constraints" in params:  # refused for categorical features
        params["monotone_constraints"] = [0 if f in cat else v for f, v in enumerate(params["monotone_constraints"])]
    data = {
        "n": int(rng.integers(120, 900)),
        "num_features": num_features,
        "num_targets": int(pick(2, 3, 5)),
        "nan": bool(rng.integers(2)),
        "num_cats": int(pick(3, 6, 12)),
    }
    return params, {
        "cat": cat,
        "weighted": bool(rng.integers(2)),
        "rounds": int(rng.integers(1, 5)),
        **data,
    }


def run_constrained_case(device, seed):
    params, data = _constrained_case(seed)
    check_against_reference(device, seed, params, **data)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", [*range(12), 101])  # 101: lambda_l1 at a bound looks like a gain that is none
def test_random_cases_match_brute_force_reference(seed, device):
    run_constrained_case(device, seed)


@pytest.mark.parametrize("device", DEVICES)
def test_one_target_limit_matches_scalar_trees(device):
    """Copies of one target: a split breaks the order for all of them or for none, which is the scalar rule."""
    X, Y = make_data(7)
    # the scalar CPU learner does not search a feature again below a node where it had no gain: no such feature here
    params = {
        "monotone_constraints": MONOTONE,
        "num_leaves": 12,
        "monotone_penalty": 0.5,
    }
    scalar_params = {**params, "objective": "regression", "tree_mode": "scalar"}
    scalar = train(device, X, Y[:, 0], scalar_params, rounds=5)
    vector = train(device, X, np.repeat(Y[:, :1], 3, axis=1), params, rounds=5)
    assert_same_structure(vector, scalar)
    np.testing.assert_allclose(
        vector.predict(X),
        np.repeat(scalar.predict(X)[:, None], 3, axis=1),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_targets_that_disagree_with_a_constraint_sit_out(device):
    """The first target rises with the feature, the second falls: the first is learned, the second stays flat."""
    x = np.repeat(np.arange(10.0), 60)
    X = np.column_stack([x, np.tile(np.arange(6.0), 100)])
    Y = np.column_stack([x, -x])
    params = {"monotone_constraints": [1, 0], "num_leaves": 8, "learning_rate": 1.0}
    bst = train(device, X, Y, params, rounds=5)
    alone = {**params, "objective": "regression", "tree_mode": "scalar"}
    scalar = train(device, X, Y[:, 0], alone, rounds=5)
    pred = bst.predict(X)
    np.testing.assert_allclose(pred[:, 0], scalar.predict(X), rtol=1e-6, atol=1e-6)
    assert np.ptp(pred[:, 0]) > 5
    np.testing.assert_allclose(pred[:, 1], pred[0, 1], atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"objective": "multiclass"},
        {"objective": "multi_label"},
        {"sketch_method": "top_k", "sketch_outputs": 2},
        {
            "objective": "multiclass",
            "sketch_method": "random_sample",
            "sketch_outputs": 2,
        },
        {"objective": "multiclass", "path_smooth": 5.0, "post_prune_gamma": 1.0},
        {"boosting": "dart", "drop_rate": 0.3},
        {"boosting": "rf", "bagging_fraction": 0.7, "bagging_freq": 1},
        {"quant_mode": "stochastic"},
        {"quant_mode": "fixedpoint", "objective": "multiclass"},
    ],
    ids=[
        "l2",
        "multiclass",
        "multi_label",
        "top_k",
        "random_sample",
        "smooth_prune",
        "dart",
        "rf",
        "quant",
        "quant_mc",
    ],
)
def test_every_output_is_monotone(extra, device):
    X, Y = make_data(9, n=1200, num_targets=4)
    label = Y
    if extra.get("objective") == "multiclass":
        label = to_classes(Y)
    elif extra.get("objective") == "multi_label":
        label = (Y > Y.mean(0)).astype(np.float64)
    params = {
        "monotone_constraints": MONOTONE,
        "num_leaves": 15,
        "num_class": 4,
        **extra,
    }
    bst = train(device, X, label, params, rounds=8)
    assert max(leaves_per_tree(bst)) > 3
    assert_monotone(bst, X, MONOTONE)


@pytest.mark.skipif(not IS_CUDA, reason="CUDA tests run only when TASK=cuda")
@pytest.mark.parametrize(
    "extra",
    [{}, {"objective": "multiclass"}, {"sketch_method": "top_k", "sketch_outputs": 2}],
)
@pytest.mark.parametrize(
    "constraints",
    [
        {"monotone_constraints": [1, -1, 0, 1, 0, 0, -1, 0]},
        {"interaction_constraints": [[0, 1, 2], [2, 3, 4], [5, 6, 7]]},
    ],
    ids=["monotone", "interaction"],
)
def test_cpu_and_cuda_grow_the_same_trees(constraints, extra):
    X, Y = make_data(11, n=1500, num_features=8, num_targets=4, cat=(2,), num_cats=9)
    label = to_classes(Y) if extra.get("objective") == "multiclass" else Y
    params = {
        **constraints,
        **extra,
        "num_leaves": 15,
        "min_data_per_group": 10,
        "num_class": 4,
    }
    cpu = train("cpu", X, label, params, rounds=5, cat=(2,))
    cuda = train("cuda", X, label, params, rounds=5, cat=(2,))
    assert max(leaves_per_tree(cpu)) > 3
    assert_same_structure(cpu, cuda)
    np.testing.assert_allclose(cpu.predict(X), cuda.predict(X), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_all_zero_constraints_change_nothing(device):
    X, Y = make_data(12)
    plain = train(device, X, Y, {"num_leaves": 9})
    zero = train(device, X, Y, {"num_leaves": 9, "monotone_constraints": [0] * 5})
    np.testing.assert_allclose(plain.predict(X), zero.predict(X), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("params", "message"),
    [
        (
            {"monotone_constraints_method": "intermediate"},
            "monotone_constraints_method=basic",
        ),
        (
            {"monotone_constraints_method": "advanced"},
            "monotone_constraints_method=basic",
        ),
        (
            {"sketch_method": "random_proj", "sketch_outputs": 2},
            "random_proj cannot be combined",
        ),
        ({"objective": "multi_quantile"}, "monotone_constraints"),
    ],
    ids=["intermediate", "advanced", "random_proj", "multi_quantile"],
)
def test_unsupported_combinations_are_refused(params, message, device):
    X, Y = make_data(13)
    label = Y[:, 0] if "objective" in params else Y
    if "objective" in params:
        params = {**params, "quantile_alpha": [0.1, 0.5, 0.9], "num_class": 3}
    with pytest.raises(flc.basic.FalcataError, match=message):
        train(device, X, label, {"monotone_constraints": MONOTONE, **params}, rounds=1)


ORDINAL = {"objective": "ordinal_cdf", "ordinal_thresholds": [-0.5, 0.0, 1.5], "num_class": 3}


@pytest.mark.parametrize("device", DEVICES)
def test_ordinal_cdf_refuses_monotone_constraints(device):
    """One sign would mean opposite directions for the thresholds on the two sides of zero."""
    X, Y = make_data(16)
    with pytest.raises(flc.basic.FalcataError, match="ordinal_cdf does not support monotone_constraints"):
        train(device, X, Y[:, 0], {**ORDINAL, "monotone_constraints": MONOTONE}, rounds=1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("boosting", ["gbdt", "dart", "rf"])
def test_interaction_constraints_with_ordinal_cdf(boosting, device):
    X, Y = make_data(16)
    params = {**ORDINAL, "interaction_constraints": GROUPS, "num_leaves": 9, "boosting": boosting}
    if boosting == "rf":
        params.update(bagging_fraction=0.6, bagging_freq=1)
    bst = train(device, X, Y[:, 0], params, rounds=6)
    assert_interactions(bst, GROUPS)
    assert max(leaves_per_tree(bst)) > 4


@pytest.mark.parametrize("fractions", [(1.0, 1.0), (1.0, 0.25), (0.6, 0.5)], ids=str)
@pytest.mark.parametrize(
    "sampling",
    [
        {"split_select_weights": [1.0] * 12},
        {"split_select_weights": [0.5, 2.0] * 6},
        {"always_split_variables": [0]},
        {"feature_groups": [0, 1] * 6},
    ],
    ids=["equal", "weights", "always", "groups"],
)
def test_custom_feature_sampling_draws_from_the_allowed_features(sampling, fractions):
    """The constraints are applied before a node's features are drawn, so every node has features to split on."""
    X, Y = make_data(14, n=2000, num_features=12)
    pairs = [[f, f + 1] for f in range(0, 12, 2)]
    params = {"interaction_constraints": pairs, "num_leaves": 15, "min_data_in_leaf": 5, "seed": 3}
    params.update(sampling, feature_fraction=fractions[0], feature_fraction_bynode=fractions[1])
    bst = train("cpu", X, Y, params, rounds=20)
    assert_interactions(bst, pairs)
    # 0.6 of the features can hold a pair only in part, and that is a tree of one feature with 13 bins
    assert min(leaves_per_tree(bst)) >= (15 if fractions[0] == 1.0 else 10)


@pytest.mark.parametrize("device", DEVICES)
def test_a_constraint_does_not_decide_exact_ties(device):
    X = np.array([[a, b] for a in (0.0, 1.0) for b in (0.0, 1.0)] * 50)
    Y = np.repeat(X.sum(1)[:, None], 2, axis=1)
    params = {"num_leaves": 2, "min_data_in_leaf": 1}
    roots = [
        train(device, X, Y, {**params, **constraint}, rounds=1).dump_model()["tree_info"][0]["tree_structure"]
        for constraint in ({}, {"monotone_constraints": [0, 1]}, {"monotone_constraints": [1, 0]})
    ]
    assert len({(root["split_feature"], root["split_gain"]) for root in roots}) == 1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("scale", [1.0, 0.1, 0.3, 1 / 7])
def test_a_target_with_equal_outputs_keeps_the_output_of_the_node(scale, direction, device):
    """The second target has the same mean on both sides. With lambda_l1 the children's outputs are worse than the
    node's, so rounding must not decide whether the target counts as moving the right way."""
    x = np.repeat([0.0, 1.0], 60)
    noise = np.tile([0.1, 0.2, 0.3, 0.7, 1.1, 1.3], 10)
    Y = np.column_stack([direction * 5.0 * x, np.concatenate([noise, noise[::-1]])]) * scale
    params = {"monotone_constraints": [direction], "num_leaves": 2, "learning_rate": 1.0, "lambda_l1": 10.0 * scale}
    bst = train(device, x[:, None], Y, params, rounds=1)
    assert leaves_per_tree(bst) == [2]
    np.testing.assert_allclose(bst.predict(x[:, None])[:, 1], (Y[:, 1].sum() - 10 * scale) / 120, rtol=1e-6)


def test_the_method_may_be_written_in_capitals():
    X, Y = make_data(15)
    params = {"monotone_constraints": MONOTONE, "num_leaves": 9}
    lower, upper = (train("cpu", X, Y, {**params, "monotone_constraints_method": m}) for m in ("basic", "BASIC"))
    np.testing.assert_array_equal(lower.predict(X), upper.predict(X))


# ---- missing labels and target_weights ----------------------------------------------------------------------------


def _masked_gradients(score, Y):
    labelled = ~np.isnan(Y)
    grad = np.where(labelled, score - np.nan_to_num(Y), 0.0).astype(np.float32).astype(np.float64)
    return grad, labelled.astype(np.float64)


def _check_constrained_splits(tree, leaf, index, X, cat, grad, own, p):
    """Every split must reach the best gain for its rows and bounds, and the best leaf must be split first."""
    hess = np.average(own, axis=1, weights=p.get("target_weights"))
    bins = []
    for f, x in enumerate(X.T):
        if f in cat:
            values, counts = np.unique(x, return_counts=True)
            bins.append({"cats": [int(c) for c in values[np.argsort(-counts, kind="stable")]]})
        else:
            bins.append({"values": np.unique(x[~np.isnan(x)]), "nan": bool(np.isnan(x).any())})
    root = _Node(np.arange(len(X)), _root_key(index), 0, None)
    root.output = _output(grad.sum(0), own.sum(0), p["lambda_l2"], len(X), 0.0, p)
    split_gains, leaf_gains = {}, []

    def walk(dumped, node, parent_split):
        _find_split(node, X, bins, cat, grad, hess, p, own)
        best = node.gain
        if "left_child" not in dumped:
            leaf_gains.append((parent_split, best if len(node.rows) > 1 else -np.inf))
            return
        f = dumped["split_feature"]
        mask = np.isin(node.rows, _rows_below(dumped["left_child"], leaf))
        l2 = p["lambda_l2"] + (p["cat_l2"] if f in cat and len(bins[f]["cats"]) + 1 > p["max_cat_to_onehot"] else 0.0)
        sides = [(grad[r].sum(0), own[r].sum(0), len(r)) for r in (node.rows[mask], node.rows[~mask])]
        node.gain = -np.inf
        _try_monotone_split(node, f, 0 if f in cat else p["monotone_constraints"][f], mask, l2, *sides, f in cat, p)
        np.testing.assert_allclose(node.gain, best, rtol=1e-6, atol=1e-7)
        split_gains[dumped["split_index"]] = node.gain
        _split_node(node, p)
        walk(dumped["left_child"], node.left, dumped["split_index"])
        walk(dumped["right_child"], node.right, dumped["split_index"])

    walk(tree, root, -1)
    for parent_split, gain in leaf_gains:
        later = [g for index, g in split_gains.items() if index > parent_split]
        if len(leaf_gains) == p["num_leaves"]:
            assert all(g >= gain * (1 - 1e-6) - 1e-7 for g in later)
        else:
            assert gain < 1e-7  # nothing left to split


def _constrained_leaves(tree, leaf, grad, own, p):
    """The final leaf values of a tree, one target at a time, from its splits and the labelled rows of each leaf."""
    out = np.empty(grad.shape)

    def value(dumped, t, parent, smooth=True):
        rows = _rows_below(dumped, leaf)
        count = own[rows, t].sum()
        q = p if smooth else {**p, "path_smooth": 0.0}
        return count, float(_output(grad[rows, t].sum(), count, p["lambda_l2"], count, parent, q))

    def walk(dumped, t, output, low, high):
        if "leaf_index" in dumped:
            out[leaf == dumped["leaf_index"], t] = output
            return
        direction = p["monotone_constraints"][dumped["split_feature"]] if dumped["decision_type"] == "<=" else 0
        children = dumped["left_child"], dumped["right_child"]
        (n_left, left), (n_right, right) = (value(child, t, output) for child in children)
        left, right = (min(max(v, low), high) for v in (left, right))
        if direction != 0 and (n_left > 0) != (n_right > 0):
            # only one child knows the target: it is free of the split, and the other one takes its nearest output
            known, other = children if n_left > 0 else children[::-1]
            walk(known, t, left if n_left > 0 else right, low, high)
            nearest = max if (direction > 0) == (n_left > 0) else min
            out[_rows_below(other, leaf), t] = nearest(out[_rows_below(known, leaf), t])
            return
        if _wrong_order(left, right, direction):
            left = right = min(max(output, low), high)
        middle = (left + right) / 2
        left_high, right_low = (min(high, middle), max(low, middle)) if direction > 0 else (high, low)
        left_low, right_high = (max(low, middle), min(high, middle)) if direction < 0 else (low, high)
        walk(children[0], t, left, left_low, left_high)
        walk(children[1], t, right, right_low, right_high)

    everyone = _rows_below(tree, leaf) if "leaf_index" not in tree else np.arange(len(leaf))
    assert len(everyone) == len(leaf)
    for t in range(grad.shape[1]):
        walk(tree, t, value(tree, t, 0.0, smooth=False)[1], -np.inf, np.inf)
    return out


def run_constrained_masked_case(device, seed):
    """One random case with constraints, missing labels and target_weights: splits, leaf values and order."""
    rng = np.random.default_rng([seed, 1336])
    num_features, num_targets = int(rng.integers(2, 7)), int(rng.integers(2, 7))
    cat = tuple(f for f in range(num_features) if rng.random() < 0.15)
    n = int(rng.choice([200, 700, 1500]))
    X, Y = make_data(seed + 5000, n, num_features, num_targets, nan=bool(rng.integers(2)), cat=cat, num_cats=8)
    Y = _mask_by_feature(rng, X, Y)
    mode = str(rng.choice(["gbdt", "gbdt", "dart", "rf"]))
    params = {
        "boosting": mode,
        "num_leaves": int(rng.integers(3, 16)),
        "min_data_in_leaf": 0,
        "min_sum_hessian_in_leaf": float(rng.choice([1.0123, 8.0123])),  # no sum of Hessians equals it
        "lambda_l1": float(rng.choice([0.0, 0.0, 2.0])),
        "lambda_l2": float(rng.choice([0.0, 1.0, 10.0])),
        "max_delta_step": float(rng.choice([0.0, 0.0, 1.0])),
        "path_smooth": float(rng.choice([0.0, 0.0, 0.0, 10.0])),
        "min_gain_to_split": 1e-3,
        "monotone_constraints": [0 if f in cat else int(rng.integers(-1, 2)) for f in range(num_features)],
        "monotone_penalty": float(rng.choice([0.0, 0.0, 0.7])),
        "learning_rate": float(rng.choice([0.3, 1.0])),
        "boost_from_average": bool(rng.integers(2)),
        "min_data_per_group": 1,
        "cat_smooth": 0.5,
        "cat_l2": 0.0,
        "max_cat_to_onehot": 20,
    }
    if mode == "rf":
        params.update(feature_fraction=0.99, bagging_fraction=0.8, bagging_freq=1)
    if mode == "dart":
        params.update(drop_rate=0.5, skip_drop=0.0)
    if rng.random() < 0.3:
        params["interaction_constraints"] = [[0], list(range(num_features))]
    if rng.random() < 0.5:
        weights = rng.choice([0.0, 0.1, 1.0, 4.0], size=num_targets)
        weights[0] = 1.0
        params["target_weights"] = weights.tolist()
    rounds = 4
    bst = train(device, X, Y, params, rounds, cat)
    if any(params["monotone_constraints"]):
        assert_monotone(bst, X, params["monotone_constraints"], must_move=False)
    if mode != "gbdt":
        return bst
    p = {**DEFAULTS, **params}
    start = np.zeros(num_targets)
    if params["boost_from_average"]:
        start = np.array([np.nanmean(y) if (~np.isnan(y)).any() else 0.0 for y in Y.T])
    score = np.tile(start, (len(X), 1))
    for i, tree in enumerate(bst.dump_model()["tree_info"]):
        grad, own = _masked_gradients(score, Y)
        after = bst.predict(X, raw_score=True, num_iteration=i + 1)
        if tree["num_leaves"] > 1:
            tree, leaf = tree["tree_structure"], bst.predict(X, pred_leaf=True).reshape(len(X), -1)[:, i]
            if p["path_smooth"] == 0:  # the search smooths by estimated row counts
                _check_constrained_splits(tree, leaf, i, X, cat, grad, own, p)
            expected = score + p["learning_rate"] * _constrained_leaves(tree, leaf, grad, own, p)
            np.testing.assert_allclose(after, expected, rtol=2e-5, atol=2e-5)
        score = after
    return bst


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(24))
def test_constraints_with_missing_labels_and_weights_match_the_reference(seed, device):
    run_constrained_masked_case(device, seed)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("missing", ["low", "high"])
def test_unlabelled_side_of_a_constrained_split_keeps_the_order(missing, direction, device):
    """The second target has no label where the first one makes a split: its outputs there follow the labelled side."""
    x = np.repeat(np.arange(10.0), 60)
    X = np.column_stack([x, np.tile(np.arange(6.0), 100)])
    Y = np.column_stack([np.where(x < 5, -4.0, 4.0), 5 + 0.2 * x + X[:, 1]]) * [direction, 1]
    Y[(x < 5) if missing == "low" else (x >= 5), 1] = np.nan
    params = {"monotone_constraints": [direction, 0], "num_leaves": 6, "learning_rate": 1.0}
    bst = train(device, X, Y, params, rounds=1)
    assert_monotone(bst, X, [direction, 0])
    pred, known = bst.predict(X)[:, 1], ~np.isnan(Y[:, 1])
    above = (missing == "high") == (direction > 0)
    np.testing.assert_allclose(pred[~known], pred[known].max() if above else pred[known].min(), rtol=1e-6)


def _one_sided_splits(bst, X, Y, constraints):
    """Count the constrained splits with a target that has labels in one child only, by what lies below them."""
    counts = Counter()
    leaves = bst.predict(X, pred_leaf=True).reshape(len(X), -1)
    labelled = ~np.isnan(Y)

    def walk(node, leaf, values, above):
        if "left_child" not in node:
            return
        children = node["left_child"], node["right_child"]
        rows = [_rows_below(child, leaf) for child in children]
        direction = constraints[node["split_feature"]] if node["decision_type"] == "<=" else 0
        found = set()
        for t in np.flatnonzero(direction != 0 and (labelled[rows[0]].any(0) != labelled[rows[1]].any(0))):
            side = 0 if labelled[rows[0], t].any() else 1
            known, other = children[side], children[1 - side]
            if "leaf_index" in known or np.ptp(values[rows[side], t]) < 1e-6:
                continue  # the labelled leaves lie on both sides of their mean only if they differ
            found.add((int(t), side))
            counts["same feature again" if known["split_feature"] == node["split_feature"] else "other feature"] += 1
            counts["unlabelled side split too"] += "leaf_index" not in other
            counts["nested"] += any(target == t for target, _ in above)
            counts["nested left and right"] += (int(t), 1 - side) in above
        for child in children:
            walk(child, leaf, values, above | found)

    for i, tree in enumerate(bst.dump_model()["tree_info"]):
        values = bst.predict(X, raw_score=True, start_iteration=i, num_iteration=1)
        walk(tree["tree_structure"], leaves[:, i], values, frozenset())
    return counts


ONE_SIDED = {
    "plain": {},
    "smooth": {"path_smooth": 20.0},
    "max_delta": {"max_delta_step": 1.0},
    "smooth-max_delta-l1": {"path_smooth": 5.0, "max_delta_step": 1.5, "lambda_l1": 2.0},
    "dart": {"boosting": "dart", "drop_rate": 0.5, "skip_drop": 0.0},
    "rf": {"boosting": "rf", "bagging_fraction": 0.7, "bagging_freq": 1},
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("name", list(ONE_SIDED))
def test_leaves_below_a_one_sided_split_keep_the_order(name, direction, device):
    """Splits below the labelled child move its leaves up and down after the split, which bounds nothing. The leaves of
    the unlabelled child, split further as well, must be ordered against all of them."""
    counts = Counter()
    for seed in range(4):
        rng = np.random.default_rng(seed)
        X = np.column_stack([rng.integers(0, 12, 3000), rng.integers(0, 6, 3000), rng.integers(0, 4, 3000)]).astype(
            float
        )
        x, z = X[:, 0], X[:, 1]
        steps = np.select([x < 3, x < 6, x < 9], [-9.0, -3.0, 3.0], 9.0) * direction
        wave = 4 * np.sin(1.7 * x) + 2 * (z - 2.5) * np.where(X[:, 2] > 1, 1, -1)
        Y = np.column_stack([steps + z, wave, -wave, wave, -wave]) + rng.normal(size=(3000, 5)) * 0.3
        Y[x < 6, 1] = np.nan  # labels on one side only, or between two splits
        Y[x >= 6, 2] = np.nan
        Y[(x < 6) | (x >= 9), 3] = np.nan
        Y[(x < 3) | (x >= 6), 4] = np.nan
        params = {"monotone_constraints": [direction, 0, 0], "num_leaves": 24, "min_data_in_leaf": 5, **ONE_SIDED[name]}
        params.update(learning_rate=0.5, lambda_l2=1.0)
        bst = train(device, X, Y, params, rounds=5)
        counts += _one_sided_splits(bst, X, Y, params["monotone_constraints"])
        grid = np.stack(np.meshgrid(np.arange(12.0), np.arange(6.0), np.arange(4.0), indexing="ij"), -1).reshape(-1, 3)
        for used in range(1, 6):  # every tree adds to an ordered model
            score = bst.predict(grid, raw_score=True, num_iteration=used).reshape(12, 24, 5)
            assert (np.diff(score, axis=0) * direction).min() >= -1e-12
    kinds = ["same feature again", "other feature", "unlabelled side split too", "nested", "nested left and right"]
    assert all(counts[kind] > 0 for kind in kinds), counts


def test_constraints_with_missing_labels_and_quantized_gradients():
    X, Y = make_data(21, n=1500)
    Y = _mask_by_feature(np.random.default_rng(21), X, Y)
    for device in DEVICES:
        for mode in ("stochastic", "fixedpoint"):
            params = {"monotone_constraints": MONOTONE, "quant_mode": mode, "target_weights": [1.0, 0.3, 2.0]}
            assert_monotone(train(device, X, Y, params, rounds=6), X, MONOTONE)


@pytest.mark.skipif(not IS_CUDA, reason="CUDA tests run only when TASK=cuda")
@pytest.mark.parametrize("extra", [{}, {"path_smooth": 10.0}, {"objective": "multi_label"}, {"boosting": "dart"}])
def test_cpu_and_cuda_agree_with_constraints_and_missing_labels(extra):
    X, Y = make_data(23, n=1500, num_targets=4)
    rng = np.random.default_rng(23)
    label = (Y > Y.mean(0)).astype(np.float64) if extra.get("objective") == "multi_label" else Y
    label[rng.random(Y.shape) < 0.25] = np.nan
    label[np.nan_to_num(X[:, 0]) <= 5, 1] = np.nan
    params = {**extra, "monotone_constraints": MONOTONE, "num_leaves": 15, "target_weights": [1.0, 0.2, 3.0, 0.7]}
    params["min_sum_hessian_in_leaf"] = 1.0123
    cpu, cuda = (train(device, X, label, params, rounds=5) for device in ("cpu", "cuda"))
    assert max(leaves_per_tree(cpu)) > 3
    assert_same_structure(cpu, cuda)
    np.testing.assert_allclose(cpu.predict(X), cuda.predict(X), rtol=1e-5, atol=1e-6)
