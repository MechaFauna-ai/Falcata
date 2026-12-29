# coding: utf-8
"""Oblivious (symmetric) multi-target vector-leaf trees, on the CPU and CUDA.

The references: a brute-force level search written here, and the scalar oblivious learner where only one target has a
gradient or where all targets are the same.
"""

import os

import numpy as np
import pytest

import falcata as lgb

_CUDA = pytest.param(
    "cuda",
    marks=pytest.mark.skipif(
        os.environ.get("TASK", "") != "cuda", reason="requires CUDA-enabled Falcata build (set TASK=cuda)"
    ),
)
DEVICES = pytest.mark.parametrize("device", ["cpu", _CUDA])


def _data(n=1500, num_targets=3, seed=5, categories=0, missing=0.05):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    X[rng.random((n, 6)) < missing] = np.nan
    F = np.nan_to_num(X)
    Y = F @ rng.normal(size=(6, num_targets)) + np.sin(3 * F[:, :1]) + rng.normal(scale=0.2, size=(n, num_targets))
    if categories:
        X[:, 5] = rng.integers(0, categories, n)
        Y += 4 * rng.normal(size=(categories, num_targets))[X[:, 5].astype(int)]
    return X, Y


def _params(device, num_targets, **extra):
    return {
        "objective": "multi_regression",
        "tree_mode": "vector_leaf",
        "tree_growth": "oblivious",
        "num_class": num_targets,
        "max_depth": 4,
        "min_data_in_leaf": 5,
        "device_type": device,
        "quant_mode": "none",
        "verbosity": -1,
        "num_threads": 2,
        "seed": 3,
        **extra,
    }


def _labels(objective, Y):
    if objective in ("multiclass", "multiclassova"):
        return np.argmax(Y, axis=1)
    return (Y > 0).astype(float) if objective == "multi_label" else Y


def _levels(tree):
    """The set of split conditions of every level."""
    levels = []
    nodes = [tree["tree_structure"]]
    while nodes:
        nodes = [node for node in nodes if "split_feature" in node]
        if nodes:
            levels.append(
                {(n["split_feature"], str(n["threshold"]), n["decision_type"], n["default_left"]) for n in nodes}
            )
        nodes = [node[side] for node in nodes for side in ("left_child", "right_child")]
    return levels


def _leaf_gain(grad, count, params, parent, hess=None, cat_l2=0.0):
    """Gain and output of one node per target, with unit hessians unless the node's hessian is given."""
    l1, l2 = params.get("lambda_l1", 0.0), params.get("lambda_l2", 0.0) + cat_l2
    hess = count if hess is None else hess
    cap, smooth = params.get("max_delta_step", 0.0), params.get("path_smooth", 0.0)
    shrunk = np.sign(grad) * np.maximum(np.abs(grad) - l1, 0.0)
    output = -shrunk / (hess + l2)
    if cap > 0:
        output = np.clip(output, -cap, cap)
    if smooth > 0 and parent is not None:
        output = output * count / (count + smooth) + parent * smooth / (count + smooth)
    gains = -(2 * shrunk * output + (hess + l2) * output**2)
    return (gains * np.asarray(params.get("target_weights", 1.0))).sum(), output


def _brute_force_tree(X, grad, params, max_depth):
    """Every level's best (feature, rows going left) over all thresholds of integer features, and the final outputs."""
    nodes = [np.arange(len(X))]
    values = [_leaf_gain(grad.sum(axis=0), len(X), params, None)]
    min_data = params["min_data_in_leaf"]
    used = 0
    for _ in range(max_depth):
        best = (params.get("min_gain_to_split", 0.0) + 1e-9, None)
        for feature in range(X.shape[1]):
            for threshold in np.unique(X[:, feature])[:-1]:
                total, valid = 0.0, False
                for rows, (gain, output) in zip(nodes, values, strict=True):
                    left = rows[X[rows, feature] <= threshold]
                    right = rows[X[rows, feature] > threshold]
                    if len(left) == 0 or len(right) == 0:
                        continue
                    if min(len(left), len(right)) < min_data:
                        valid = False
                        break
                    valid = True
                    total += (
                        sum(_leaf_gain(grad[s].sum(axis=0), len(s), params, output)[0] for s in (left, right)) - gain
                    )
                else:
                    if valid and total > best[0] * (1 + 1e-12):
                        best = (total, (feature, threshold))
        if best[1] is None:
            break
        feature, threshold = best[1]
        next_nodes, next_values = [], []
        for rows, (_, output) in zip(nodes, values, strict=True):
            goes_left = X[rows, feature] <= threshold
            for side in (rows[goes_left], rows[~goes_left]):
                next_nodes.append(side)
                next_values.append(
                    _leaf_gain(grad[side].sum(axis=0), len(side), params, output) if len(side) else (0.0, output)
                )
        nodes, values = next_nodes, next_values
        used += 1
    prediction = np.zeros_like(grad)
    for rows, (_, output) in zip(nodes, values, strict=True):
        prediction[rows] = output
    return used, prediction


def _splitmix(state):
    while True:
        state = (state + 0x9E3779B97F4A7C15) % 2**64
        z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) % 2**64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) % 2**64
        yield z ^ (z >> 31)


def _search_gradients(raw, y, weight, tree_index, params):
    """The gradients (one column per searched target) and the shared hessians that a tree's split search sees."""
    n, num_targets = raw.shape
    if params["objective"] == "multi_regression":
        grad, hess = raw - y, np.ones_like(raw)
    elif params["objective"] == "multiclass":
        prob = np.exp(raw - raw.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        grad = prob - np.eye(num_targets)[y.astype(int)]
        hess = num_targets / (num_targets - 1) * prob * (1 - prob)
    else:
        prob = 1 / (1 + np.exp(-raw))
        grad, hess = prob - y, prob * (1 - prob)
    weight = np.ones(n) if weight is None else weight
    hess = np.average(hess, axis=1, weights=params.get("target_weights"))
    grad, hess = grad * weight[:, None], hess * weight
    if num_targets > 16:
        draws = _splitmix((params["seed"] << 32) ^ ((tree_index * 0x9E3779B97F4A7C15) % 2**64) ^ 0xD1B54A32D192ED03)
        if params.get("sketch_method", "auto") == "random_sample":
            chosen = list(range(num_targets))
            for k in range(16):
                other = k + next(draws) % (num_targets - k)
                chosen[k], chosen[other] = chosen[other], chosen[k]
            grad = grad[:, chosen[:16]]
        else:
            count = num_targets * 16
            words = [next(draws) for _ in range((count + 63) // 64)]
            signs = np.array([1.0 if words[b // 64] >> (b % 64) & 1 else -1.0 for b in range(count)])
            signs = signs.reshape(num_targets, 16)
            for k in np.flatnonzero(np.abs(signs.sum(axis=0)) == num_targets):
                signs[next(draws) % num_targets, k] *= -1
            grad = grad @ signs / 4.0
    return grad, hess


def _goes_left(x, level):
    """Whether each value takes the left side of a level's split."""
    _, threshold, decision, default_left, missing = level
    if decision == "==":
        return np.isin(np.where(np.isnan(x), -1, x), [int(c) for c in threshold.split("||")])
    is_missing = (
        np.isnan(x) if missing == "NaN" else np.isnan(x) | (x == 0) if missing == "Zero" else np.zeros(len(x), bool)
    )
    return np.where(is_missing, default_left, np.nan_to_num(x) <= float(threshold))


def _splits_by_level(tree):
    levels = []
    nodes = [tree["tree_structure"]]
    while nodes := [node for node in nodes if "split_feature" in node]:
        n = nodes[0]
        keys = ("split_feature", "threshold", "decision_type", "default_left", "missing_type")
        levels.append(tuple(str(n[k]) if k == "threshold" else n[k] for k in keys))
        nodes = [node[side] for node in nodes for side in ("left_child", "right_child")]
    return levels


def assert_same_model_or_tie(a, b, X, y, weight, params):
    """Two devices must grow the same trees until a level where both splits have the same gain in the data.

    The gains are computed here from the rows, the labels and the trees before. Returns whether there was such a tie;
    after it the models may differ.
    """
    trees = [booster.dump_model()["tree_info"] for booster in (a, b)]
    assert len(trees[0]) == len(trees[1])
    for i, pair in enumerate(zip(*trees, strict=True)):
        first, second = (_splits_by_level(tree) for tree in pair)
        if first == second:
            continue
        same = next(d for d in range(max(len(first), len(second))) if first[d : d + 1] != second[d : d + 1])
        if i == 0:
            raw = [_average_scores(y, weight, params)] * 2
        else:
            raw = [m.predict(X, raw_score=True, num_iteration=i) for m in (a, b)]
        np.testing.assert_allclose(raw[1], raw[0], rtol=1e-4, atol=1e-4)
        grad, hess = _search_gradients(raw[0], y, weight, i, params)
        nodes = [(np.arange(len(X)), None, 0.0)]
        for level in first[:same]:
            nodes, _, _ = _split_level(nodes, X, grad, hess, level, params)
        gains, sizes = [], []
        for levels in (first, second):
            if same < len(levels):
                _, gain, size = _split_level(nodes, X, grad, hess, levels[same], params)
                gains.append(gain)
                sizes.append(size)
            else:
                gains.append(params.get("min_gain_to_split", 0.0))  # this device found nothing better than that
        assert abs(gains[0] - gains[1]) <= 5e-7 * max(sizes), (
            f"tree {i}, level {same}: {first[same : same + 1]} has gain {gains[0]}, "
            f"{second[same : same + 1]} has gain {gains[1]}"
        )
        return True
    pred = a.predict(X)
    np.testing.assert_allclose(b.predict(X), pred, rtol=1e-3, atol=1e-3 * (1 + np.abs(pred).max()))
    return False


def _average_scores(y, weight, params):
    if params["objective"] == "multi_regression":
        scores = np.average(y, axis=0, weights=weight)
    elif params["objective"] == "multiclass":
        share = np.average(np.eye(params["num_class"])[y.astype(int)], axis=0, weights=weight)
        scores = np.log(np.maximum(share, 1e-15))
    else:
        share = np.clip(np.average(y, axis=0, weights=weight), 1e-15, 1 - 1e-15)
        scores = np.log(share / (1 - share))
    return np.tile(scores, (len(y), 1))


def _split_level(nodes, X, grad, hess, level, params):
    """Split every node; the children, the level's gain, and the size of the terms the gain is the difference of."""
    feature, _, decision, _, _ = level
    categories = len(np.unique(X[:, feature])) if decision == "==" else 0
    cat_l2 = params.get("cat_l2", 10.0) if categories > params.get("max_cat_to_onehot", 4) else 0.0

    def value(rows, l2, parent):
        return _leaf_gain(grad[rows].sum(axis=0), len(rows), params, parent, hess[rows].sum(), l2)

    children, gain, size = [], 0.0, 1e-9
    for rows, parent, node_l2 in nodes:
        output = value(rows, node_l2, parent)[1] if len(rows) else parent
        left = _goes_left(X[rows, feature], level)
        parts = rows[left], rows[~left]
        children += [(part, output, cat_l2) for part in parts]
        if min(len(part) for part in parts) > 0:
            terms = [value(part, cat_l2, output)[0] for part in parts] + [-value(rows, 0.0, parent)[0]]
            gain += sum(terms)
            size += np.abs(terms).sum()
    return children, gain, size


def _category_keys(ratio):
    """The projection of the categories' centred gradients per hessian [category, target] on their first principal
    direction, from 12 power iterations; the first of its largest entries is positive."""
    centred = ratio - ratio.mean(axis=0)
    size = np.abs(centred).max()
    if size == 0:
        return np.zeros(len(ratio))
    cov = (centred / size).T @ (centred / size)
    variance = np.diag(cov)
    start = np.argmax(variance >= 0.999 * variance.max())
    direction = np.where(cov[:, start] < -1e-6 * variance.max(), -1.0, 1.0) * (1 + 1e-3 * np.arange(len(cov)))
    for _ in range(12):
        direction = cov @ direction
        direction /= np.linalg.norm(direction)
    largest = np.argmax(np.abs(direction) >= 0.999 * np.abs(direction).max())
    return centred @ direction * np.sign(direction[largest])


def _candidate_levels(nodes, X, grad, hess, categories, params):
    """Every level split the search may choose, as in _splits_by_level, with the fewest rows a side must have."""
    rows = np.concatenate([node[0] for node in nodes])
    min_data = params["min_data_in_leaf"]
    for feature in range(X.shape[1]):
        column = X[rows, feature]
        values = np.unique(column[~np.isnan(column)])
        if feature not in categories:
            has_nan = bool(np.isnan(X[:, feature]).any())
            for threshold in values[: None if has_nan else -1]:
                for default_left in (True, False) if has_nan else (True,):
                    yield (feature, str(threshold), "<=", default_left, "NaN" if has_nan else "None"), min_data
            continue
        if len(values) < 2:
            continue
        if len(values) <= params["max_cat_to_onehot"]:
            for value in values:
                yield (feature, str(int(value)), "==", False, "NaN"), min_data
            continue
        member = column[:, None] == values
        target_scale = np.sqrt(params.get("target_weights", np.ones(grad.shape[1])))
        ratio = (member.T @ grad[rows] * target_scale) / (member.T @ hess[rows] + params["cat_smooth"])[:, None]
        order = np.lexsort((values, _category_keys(ratio)))
        for direction in (order, order[::-1]):
            group = 0
            for size in range(1, min(len(values) - 1, 32) + 1):
                group += member[:, direction[size - 1]].sum()
                if group >= params["min_data_per_group"]:
                    group = 0
                    chosen = "||".join(str(int(v)) for v in values[direction[:size]])
                    yield (feature, chosen, "==", False, "NaN"), max(min_data, params["min_data_per_group"])


def _is_allowed(nodes, X, hess, level, min_side, params):
    """Whether some node is split, and no side of a node that is split falls below the minimums. With true row counts."""
    split = False
    for rows, _, _ in nodes:
        left = _goes_left(X[rows, level[0]], level)
        if left.any() and not left.all():
            split = True
            for side in (rows[left], rows[~left]):
                if len(side) < min_side or hess[side].sum() < params["min_sum_hessian_in_leaf"]:
                    return False
    return split


def _true_count_case(seed):
    rng = np.random.default_rng(seed)
    n, num_targets = int(rng.integers(200, 700)), int(rng.choice([2, 3, 5, 18]))
    X = rng.integers(0, rng.integers(3, 30), size=(n, 3)).astype(float)
    if rng.random() < 0.4:
        X[rng.random(n) < 0.2, 1] = np.nan
    categories = [0] if rng.random() < 0.5 else []
    if categories:
        X[:, 0] = rng.permutation(np.arange(n) % int(rng.choice([3, 8])))
    Y = np.sin(np.nan_to_num(X) @ rng.normal(size=(3, num_targets))) + 0.5 * rng.normal(size=(n, num_targets))
    objective = str(rng.choice(["multi_regression", "multiclass", "multi_label"]))
    weight = rng.uniform(0.2, 3, n) if objective == "multi_regression" or rng.random() < 0.5 else None
    if weight is not None and rng.random() < 0.4:
        weight[rng.random(n) < 0.15] = 0
    params = _params("cpu", num_targets, objective=objective, seed=seed, learning_rate=0.3)
    params.update(
        min_data_in_leaf=int(rng.choice([1, 5, 20])),
        min_sum_hessian_in_leaf=float(rng.choice([1e-3, 1e-3, 3.0])),
        lambda_l2=float(rng.choice([0, 1.0])),
        min_data_per_group=int(rng.choice([1, 20])),
        max_cat_to_onehot=4,
        cat_smooth=1.0,
        cat_l2=2.0,
        min_data_in_bin=1,
    )
    if rng.random() < 0.3:
        params.update(path_smooth=5.0, min_data_in_leaf=max(params["min_data_in_leaf"], 2))
    if num_targets <= 16 and rng.random() < 0.3:
        params["target_weights"] = [1.0, 3.0, *rng.choice([0.2, 3.0], size=num_targets - 2)]
    return X, _labels(objective, Y), weight, categories, params


@DEVICES
@pytest.mark.parametrize("seed", range(24))
def test_no_level_has_a_better_split_by_true_row_counts(seed, device):
    """Weights and hessians that differ between rows: the rows of a side cannot be told from its hessian sum. An empty
    side that seems to have rows would rule out the split for the whole level."""
    X, y, weight, categories, params = _true_count_case(seed)
    data = lgb.Dataset(X, y, weight=weight, categorical_feature=categories, params={"min_data_in_bin": 1})
    booster = lgb.train({**params, "device_type": device}, data, 3)
    searched = 0
    for i, tree in enumerate(booster.dump_model()["tree_info"]):
        raw = booster.predict(X, raw_score=True, num_iteration=i) if i else _average_scores(y, weight, params)
        grad, hess = _search_gradients(raw, y, weight, i, params)
        nodes = [(np.arange(len(X)), None, 0.0)]
        chosen_levels = _splits_by_level(tree)
        for depth in range(params["max_depth"]):
            if max(len(rows) for rows, _, _ in nodes) < 2 * params["min_data_in_leaf"]:
                break
            best, best_size, best_level = 0.0, 1e-9, None
            for level, min_side in _candidate_levels(nodes, X, grad, hess, categories, params):
                if _is_allowed(nodes, X, hess, level, min_side, params):
                    _, gain, size = _split_level(nodes, X, grad, hess, level, params)
                    if gain > best:
                        best, best_size, best_level = gain, size, level
            chosen = chosen_levels[depth] if depth < len(chosen_levels) else None
            gain = 0.0
            if chosen is not None:
                assert _is_allowed(nodes, X, hess, chosen, params["min_data_in_leaf"], params)
                nodes, gain, _ = _split_level(nodes, X, grad, hess, chosen, params)
            searched += 1
            assert gain >= best - 1e-5 * best_size, (
                f"tree {i}, level {depth}: {chosen} {gain}, best {best_level} {best}"
            )
            if chosen is None:
                break
    assert searched >= 3


@DEVICES
@pytest.mark.parametrize("seed", range(12))
def test_trees_match_a_brute_force_level_search(seed, device):
    rng = np.random.default_rng(100 + seed)
    n, num_targets = int(rng.integers(60, 400)), int(rng.integers(2, 7))
    X = rng.integers(0, 9, size=(n, 3)).astype(float)
    Y = np.stack([np.sin(X @ rng.normal(size=3)) for _ in range(num_targets)], axis=1)
    Y += 0.3 * rng.normal(size=Y.shape)
    options = {
        "min_data_in_leaf": int(rng.choice([1, 5, 15])),
        "lambda_l1": float(rng.choice([0, 0, 2.0])),
        "lambda_l2": float(rng.choice([0, 1.0])),
        "max_delta_step": float(rng.choice([0, 0, 0.3])),
        "path_smooth": float(rng.choice([0, 0, 5.0])),
        "min_gain_to_split": float(rng.choice([0, 1.0])),
    }
    if options["path_smooth"] > 0:
        options["min_data_in_leaf"] = max(options["min_data_in_leaf"], 2)  # smoothing raises it
    depth = int(rng.integers(1, 6))
    if rng.random() < 0.5:
        options["target_weights"] = [1.0, *rng.choice([0.1, 1.0, 4.0], size=num_targets - 1)]
    params = _params(device, num_targets, max_depth=depth, learning_rate=1.0, min_sum_hessian_in_leaf=0, **options)
    data = lgb.Dataset(X, Y, params={"min_data_in_bin": 1})
    booster = lgb.train({**params, "min_data_in_bin": 1}, data, 1)
    used, expected = _brute_force_tree(X, Y.mean(axis=0) - Y, options, depth)
    assert len(_levels(booster.dump_model()["tree_info"][0])) == used
    np.testing.assert_allclose(booster.predict(X), Y.mean(axis=0) + expected, rtol=1e-5, atol=1e-5)


@DEVICES
@pytest.mark.parametrize("objective", ["multi_regression", "multiclass", "multi_label", "multi_quantile"])
@pytest.mark.parametrize("categories", [0, 4, 25])
def test_every_level_has_one_split(categories, objective, device):
    X, Y = _data(categories=categories)
    params = _params(device, 3, objective=objective, cat_smooth=1.0, min_data_per_group=5)
    y = _labels(objective, Y)
    if objective == "multi_quantile":
        params["quantile_alphas"] = [0.2, 0.5, 0.8]
        y = Y[:, 0]
    data = lgb.Dataset(X, y, categorical_feature=[5] if categories else [], free_raw_data=False)
    booster = lgb.Booster(params, data)
    for _ in range(6):
        booster.update()
    trees = booster.dump_model()["tree_info"]
    assert len(trees) == 6
    for tree in trees:
        levels = _levels(tree)
        assert tree["num_leaves"] == 2 ** len(levels) > 1
        assert all(len(level) == 1 for level in levels)
    np.testing.assert_allclose(booster._Booster__inner_predict(data_idx=0), booster.predict(X), rtol=1e-5, atol=1e-5)


@DEVICES
@pytest.mark.parametrize("categories", [0, 25])
@pytest.mark.parametrize(
    "options", [{}, {"lambda_l1": 1.0, "path_smooth": 3.0}, {"max_delta_step": 0.4}, {"extra_trees": True}]
)
def test_equal_targets_match_the_scalar_learner(options, categories, device):
    X, Y = _data(categories=categories)
    y = Y[:, 0]
    cats = [5] if categories else []
    params = _params(device, 4, cat_smooth=1.0, min_data_per_group=5, **options)
    vector = lgb.train(params, lgb.Dataset(X, np.stack([y] * 4, axis=1), categorical_feature=cats), 8)
    scalar_params = {**params, "objective": "regression", "tree_mode": "scalar"}
    scalar_params["num_class"] = 1
    scalar = lgb.train(scalar_params, lgb.Dataset(X, y, categorical_feature=cats), 8)
    assert not categories or any(tree["num_cat"] > 0 for tree in vector.dump_model()["tree_info"])
    prediction = vector.predict(X)
    for target in range(4):
        np.testing.assert_allclose(prediction[:, target], scalar.predict(X), rtol=1e-5, atol=1e-5)


@DEVICES
@pytest.mark.parametrize("path_smooth", [0.0, 5.0])
@pytest.mark.parametrize("objective", ["multi_regression", "multiclass"])
def test_leaves_without_rows_take_their_parents_output(objective, path_smooth, device):
    """Feature 1 splits only the rows with feature 0 high, so the level leaves the other side with an empty child."""
    rng = np.random.default_rng(2)
    X = np.zeros((900, 2))
    X[300:, 0] = 1
    X[600:, 1] = 1
    group = np.array([0] * 300 + [1] * 300 + [2] * 300)
    Y = np.eye(3)[group] * [8, 4, 4] + rng.normal(scale=0.05, size=(900, 3))
    y = group if objective == "multiclass" else Y
    params = _params(device, 3, objective=objective, max_depth=2, path_smooth=path_smooth, learning_rate=1.0)
    booster = lgb.train(params, lgb.Dataset(X, y), 1)
    assert booster.dump_model()["tree_info"][0]["num_leaves"] == 4
    # no training row has (0, 1): the row must get what the rows with feature 0 low get
    seen, unseen = booster.predict(np.array([[0.0, 0.0], [0.0, 1.0]]), raw_score=True)
    assert np.abs(seen).max() > 0.1
    if path_smooth == 0.0:
        np.testing.assert_allclose(unseen, seen, rtol=1e-6)
    else:
        assert np.abs(unseen - seen).max() < 0.1 * np.abs(seen).max()


@DEVICES
@pytest.mark.parametrize(
    "options",
    [
        {"use_quantized_grad": True},
        {"use_quantized_grad": True, "quant_train_renew_leaf": True, "objective": "multiclass"},
        {"sketch_method": "random_proj", "sketch_outputs": 2},
        {"sketch_method": "top_k", "sketch_outputs": 2, "lambda_l1": 0.5},
        {"feature_fraction": 0.7, "feature_fraction_bynode": 0.7},
        {"bagging_freq": 1, "bagging_fraction": 0.6},
        {"boosting": "dart", "drop_rate": 0.4},
        {"boosting": "rf", "bagging_freq": 1, "bagging_fraction": 0.7},
        {"objective": "multi_label", "is_unbalance": False},
    ],
    ids="-".join,
)
def test_other_options_train_a_useful_model(options, device):
    quantized = options.get("use_quantized_grad", False)
    categories = 6
    X, Y = _data(categories=categories)
    objective = options.get("objective", "multi_regression")
    y = _labels(objective, Y)
    params = _params(device, 3, **options)
    if quantized:
        params.pop("quant_mode")
    booster = lgb.train(params, lgb.Dataset(X, y, categorical_feature=[5] if categories else []), 25)
    for tree in booster.dump_model()["tree_info"]:
        assert all(len(level) == 1 for level in _levels(tree))
    prediction = booster.predict(X)
    if objective == "multiclass":
        assert np.mean(np.argmax(prediction, axis=1) == y) > 0.7
    elif objective == "multi_label":
        assert np.mean((prediction > 0.5) == y) > 0.75
    else:
        assert np.mean((prediction - Y) ** 2) < 0.6 * np.mean((Y - Y.mean(axis=0)) ** 2)


@DEVICES
def test_integer_weights_equal_repeated_rows(device):
    X, Y = _data()
    X = X.round(1)
    X[np.random.default_rng(1).random(X.shape) < 0.3] = 0
    weight = np.random.default_rng(2).integers(1, 5, len(X))
    # without minimums the numbers of rows, which differ, decide nothing
    params = _params(device, 2, zero_as_missing=True, min_data_in_leaf=0, min_sum_hessian_in_leaf=0, min_data_in_bin=1)
    y = np.stack([Y[:, 0]] * 2, axis=1)
    weighted = lgb.train(params, lgb.Dataset(X, y, weight=weight), 6)
    scalar_params = {**params, "objective": "regression", "tree_mode": "scalar", "num_class": 1}
    repeated = lgb.train(scalar_params, lgb.Dataset(np.repeat(X, weight, axis=0), np.repeat(Y[:, 0], weight)), 6)
    np.testing.assert_allclose(weighted.predict(X)[:, 1], repeated.predict(X), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="requires CUDA-enabled Falcata build (set TASK=cuda)")
@pytest.mark.parametrize("min_data", [1, 20])
@pytest.mark.parametrize("seed", range(4))
def test_weighted_equal_targets_match_the_scalar_learner_on_cuda(seed, min_data):
    """On CUDA, scalar oblivious trees count the rows of a bin; on the CPU they estimate them from the hessians."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(2000, 4))
    X[:, :2] = rng.integers(0, 25, (2000, 2))
    y = np.sin(2 * X[:, 0]) + X @ rng.normal(size=4) + 0.3 * rng.normal(size=2000)
    weight = rng.uniform(0.2, 3, 2000)
    params = _params("cuda", 2, max_depth=5, min_data_in_leaf=min_data)
    scalar_params = {**params, "objective": "regression", "tree_mode": "scalar", "num_class": 1}
    scalar = lgb.train(scalar_params, lgb.Dataset(X, y, weight=weight), 5).predict(X)
    for device in ("cpu", "cuda"):
        data = lgb.Dataset(X, np.stack([y, y], axis=1), weight=weight)
        vector = lgb.train({**params, "device_type": device}, data, 5).predict(X)
        np.testing.assert_allclose(vector[:, 1], scalar, rtol=1e-4, atol=1e-4, err_msg=device)


@pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="requires CUDA-enabled Falcata build (set TASK=cuda)")
@pytest.mark.parametrize("categories", [0, 4, 25])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"objective": "multiclass"},
        {"lambda_l1": 0.5, "path_smooth": 2.0, "max_delta_step": 0.5},
        {"extra_trees": True, "feature_fraction_bynode": 0.6},
    ],
    ids=["plain", "multiclass", "regularized", "sampled"],
)
def test_cuda_matches_the_cpu(options, categories):
    X, Y = _data(categories=categories)
    y = _labels(options.get("objective", "multi_regression"), Y)
    cats = [5] if categories else []
    boosters = [
        lgb.train(_params(device, 3, **options), lgb.Dataset(X, y, categorical_feature=cats), 8)
        for device in ("cpu", "cuda")
    ]
    assert not categories or any(tree["num_cat"] > 0 for tree in boosters[0].dump_model()["tree_info"])
    cpu, cuda = (booster.predict(X) for booster in boosters)
    np.testing.assert_allclose(cuda, cpu, rtol=1e-4, atol=1e-4)


def _random_case(seed):
    rng = np.random.default_rng(seed)
    n, num_features, num_targets = int(rng.integers(100, 2000)), int(rng.integers(1, 7)), int(rng.integers(2, 20))
    X = rng.normal(size=(n, num_features))
    X[rng.random(X.shape) < rng.choice([0, 0.2])] = np.nan
    if rng.random() < 0.3:
        X = np.round(X * 2) / 2
    categories = [0] if rng.random() < 0.5 else []
    if categories:
        X[:, 0] = rng.integers(0, int(rng.integers(2, 30)), n)
    signal = np.nan_to_num(X) @ rng.normal(size=num_features)
    Y = np.stack([signal + rng.normal(size=n) * (t % 5 + 1) for t in range(num_targets)], axis=1)
    weight = rng.uniform(0.5, 2, n) if rng.random() < 0.3 else None
    objective = str(rng.choice(["multi_regression", "multiclass", "multi_label"]))
    params = _params("cpu", num_targets, objective=objective, seed=seed, learning_rate=0.3)
    params.update(
        max_depth=int(rng.integers(1, 7)),
        min_data_in_leaf=int(rng.choice([1, 5, 20])),
        lambda_l2=float(rng.choice([0, 1.0])),
        max_bin=int(rng.choice([15, 63, 255])),
        cat_smooth=1.0,
        min_data_per_group=int(rng.choice([1, 10])),
    )
    for name, value in (("lambda_l1", 1.0), ("path_smooth", 5.0), ("max_delta_step", 0.1), ("min_gain_to_split", 1.0)):
        if rng.random() < 0.25:
            params[name] = value
    if "lambda_l1" in params or "max_delta_step" in params:
        params["sketch_method"] = "random_sample"
    if rng.random() < 0.3:
        params["feature_fraction_bynode"] = 0.6
    if num_targets <= 16 and rng.random() < 0.3:
        params["target_weights"] = [1.0, *rng.choice([0.0, 0.2, 3.0], size=num_targets - 1)]
    return X, _labels(objective, Y - Y.mean(axis=0)), weight, categories, params


@pytest.mark.parametrize("seed", range(6))
def test_the_tie_check_tells_ties_from_wrong_splits(seed):
    X, y, weight, categories, params = _random_case(seed)
    X = np.column_stack([X, X])  # every split has an equal one on the other copy
    num_features = X.shape[1] // 2
    cats = categories + [c + num_features for c in categories]
    data = lgb.Dataset(X, y, weight=weight, categorical_feature=cats)
    booster = lgb.train({**params, "max_depth": 3, "min_gain_to_split": 0.0}, data, 3)
    assert not assert_same_model_or_tie(booster, booster, X, y, weight, params)

    def edited(line, change):
        text = booster.model_to_string()
        start = text.index(line, text.index("Tree=2")) + len(line)
        end = text.index("\n", start)
        return lgb.Booster(model_str=text[:start] + " ".join(map(change, text[start:end].split())) + text[end:])

    other_copy = edited("split_feature=", lambda f: str((int(f) + num_features) % (2 * num_features)))
    assert assert_same_model_or_tie(booster, other_copy, X, y, weight, params)
    if booster.dump_model()["tree_info"][2]["tree_structure"].get("decision_type") == "<=":
        shifted = edited("threshold=", lambda t: str(float(t) + 0.7))
        with pytest.raises(AssertionError, match="has gain"):
            assert_same_model_or_tie(booster, shifted, X, y, weight, params)


@pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="requires CUDA-enabled Falcata build (set TASK=cuda)")
@pytest.mark.parametrize("seed", range(30))
def test_cuda_and_cpu_differ_only_after_ties(seed):
    X, y, weight, categories, params = _random_case(seed)
    cpu, cuda = (
        lgb.train({**params, "device_type": d}, lgb.Dataset(X, y, weight=weight, categorical_feature=categories), 5)
        for d in ("cpu", "cuda")
    )
    assert_same_model_or_tie(cpu, cuda, X, y, weight, params)


@pytest.mark.parametrize("params", [{"device_type": "cuda", "num_gpu": 2}, {"device_type": "metal"}])
def test_unsupported_devices_are_refused(params):
    X, Y = _data(200)
    with pytest.raises(lgb.basic.FalcataError, match="tree_growth=oblivious with tree_mode=vector_leaf|metal|Metal"):
        lgb.train({**_params("cpu", 3), **params}, lgb.Dataset(X, Y), 1)


@DEVICES
@pytest.mark.parametrize("objective", ["multi_regression", "multi_label"])
def test_missing_labels_are_refused(objective, device):
    X, Y = _data(200)
    labels = _labels(objective, Y)
    labels[3, 1] = np.nan
    with pytest.raises(
        lgb.basic.FalcataError, match="oblivious with tree_mode=vector_leaf does not support missing labels"
    ):
        lgb.train(_params(device, 3, objective=objective), lgb.Dataset(X, labels), 1)


@DEVICES
@pytest.mark.parametrize("objective", ["era_corr", "era_sharpe"])
@pytest.mark.parametrize("sketch_method", ["none", "random_proj"])
def test_targets_with_their_own_hessians_are_refused(objective, sketch_method, device):
    X, Y = _data(200)
    params = _params(device, 3, objective=objective, sketch_method=sketch_method)
    with pytest.raises(lgb.basic.FalcataError, match=f"does not support objective={objective}"):
        lgb.train(params, lgb.Dataset(X, Y, era=np.repeat(np.arange(10), 20)), 1)


def _booster(device, X, labels, **extra):
    params = _params(device, 3, **extra)
    data = lgb.Dataset(X, labels, params=params, free_raw_data=False)
    return lgb.Booster(params, data), data


def _with_nan(labels):
    labels = labels.copy()
    labels[5, 1] = np.nan
    return labels


@DEVICES
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint", "stochastic"])
@pytest.mark.parametrize("objective", ["multi_regression", "multi_label"])
@pytest.mark.parametrize("trees_before", [0, 2])
def test_refused_labels_leave_the_booster_as_it_was(trees_before, objective, quant_mode, device):
    """Such labels used to be refused only after GBDT had taken the new objective, which was then freed, and after it had
    added the averages of the labels to the scores."""
    X, Y = _data(800)
    labels = _labels(objective, Y + 10 * (objective == "multi_regression"))
    options = {"objective": objective, "quant_mode": quant_mode}
    if quant_mode == "none" and device == "cuda":
        options["cuda_plan"] = "auto,nonquant_deterministic:on"
    booster, data = _booster(device, X, labels, **options)
    expected, _ = _booster(device, X, labels, **options)
    for _ in range(trees_before):
        booster.update()
        expected.update()
    data.set_label(_with_nan(labels))
    for _ in range(3):
        with pytest.raises(lgb.basic.FalcataError, match="missing labels"):
            booster.update()
        if trees_before:
            np.testing.assert_array_equal(booster.predict(X), expected.predict(X))
    data.set_label(labels)
    for _ in range(2):
        booster.update()
        expected.update()
    np.testing.assert_allclose(booster.predict(X), expected.predict(X), rtol=1e-6)
    np.testing.assert_allclose(booster._Booster__inner_predict(data_idx=0), booster.predict(X), rtol=1e-4, atol=1e-5)


@DEVICES
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
def test_a_refused_reset_leaves_the_booster_as_it_was(quant_mode, device):
    X, Y = _data(800)
    options = {"tree_growth": "leaf_wise", "num_leaves": 9, "quant_mode": quant_mode}
    options["cuda_plan"] = "auto,nonquant_deterministic:on"
    booster, _ = _booster(device, X, _with_nan(Y), **options)
    expected, _ = _booster(device, X, _with_nan(Y), **options)
    for _ in range(2):
        booster.update()
        with pytest.raises(lgb.basic.FalcataError, match="missing labels"):
            booster.reset_parameter({"tree_growth": "oblivious", "max_depth": 5})
        expected.update()
    np.testing.assert_allclose(booster.predict(X), expected.predict(X), rtol=1e-6)


@DEVICES
def test_a_refused_objective_leaves_the_booster_as_it_was(device):
    X, Y = _data(800)
    params = _params(device, 3, metric="none")
    data = lgb.Dataset(X, Y, era=np.repeat(np.arange(8), 100), params=params, free_raw_data=False)
    booster = lgb.Booster(params, data)
    booster.update()
    before = booster.predict(X)
    with pytest.raises(lgb.basic.FalcataError, match="does not support objective=era_corr"):
        booster.reset_parameter({"objective": "era_corr"})
    np.testing.assert_array_equal(booster.predict(X), before)
    booster.update()
    expected, _ = _booster(device, X, Y)
    expected.update()
    expected.update()
    np.testing.assert_allclose(booster.predict(X), expected.predict(X), rtol=1e-6)


@DEVICES
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
def test_missing_labels_train_after_leaving_oblivious_growth(quant_mode, device):
    X, Y = _data(800)
    booster, data = _booster(device, X, Y, quant_mode=quant_mode)
    booster.update()
    data.set_label(_with_nan(Y))
    booster.reset_parameter({"tree_growth": "leaf_wise"})
    booster.update()
    assert booster.num_trees() == 2
    assert np.isfinite(booster.predict(X)).all()


@DEVICES
@pytest.mark.parametrize("max_cat_to_onehot", [1, 50], ids=["sorted", "onehot"])
@pytest.mark.parametrize("renew", [False, True])
def test_quantized_categories_match_the_scalar_learner(renew, max_cat_to_onehot, device):
    X, Y = _data(categories=12, missing=0.0)
    options = {"quant_mode": "fixedpoint", "max_cat_to_onehot": max_cat_to_onehot, "cat_smooth": 1.0}
    options.update(quant_train_renew_leaf=renew, min_data_per_group=10)
    data = {"categorical_feature": [5]}
    vector = lgb.train(_params(device, 3, **options), lgb.Dataset(X, np.repeat(Y[:, :1], 3, axis=1), **data), 4)
    scalar_params = {**_params(device, 1, **options), "objective": "regression", "tree_mode": "scalar"}
    scalar = lgb.train(scalar_params, lgb.Dataset(X, Y[:, 0], **data), 4)
    assert any(tree["num_cat"] > 0 for tree in vector.dump_model()["tree_info"])
    expected = np.repeat(scalar.predict(X)[:, None], 3, axis=1)
    np.testing.assert_allclose(vector.predict(X), expected, rtol=1e-5, atol=1e-5)


@DEVICES
@pytest.mark.parametrize("weights", [None, [1.0, 2.0, 1.0]])
def test_an_unsplit_bagged_forest_predicts_the_averages_of_its_bags(weights, device):
    X, Y = _data()
    params = _params(device, 3, boosting="rf", bagging_fraction=0.7, bagging_freq=1, path_smooth=5.0)
    params.update(min_gain_to_split=1e12, num_leaves=9, **({"target_weights": weights} if weights else {}))
    prediction, expected = (
        lgb.train({**params, "tree_growth": growth}, lgb.Dataset(X, Y + 10), 3).predict(X)
        for growth in ("oblivious", "leaf_wise")
    )
    assert np.ptp(prediction, axis=0).max() == 0
    # the bags are not the whole data, and both kinds of tree draw the same ones
    assert np.abs(prediction[0] - (Y + 10).mean(axis=0)).max() > 1e-4
    np.testing.assert_allclose(prediction, expected, rtol=1e-7)


@DEVICES
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
@pytest.mark.parametrize("extra", [{}, {"target_weights": [1.0, 2.0, 1.0]}], ids=["plain", "weights"])
def test_growth_can_be_changed_between_trees(extra, quant_mode, device):
    """CUDA keeps no leaf-wise histograms while it grows oblivious trees, so it must get and release them."""
    X, Y = _data(categories=12)
    params = _params(device, 3, quant_mode=quant_mode, num_leaves=16)
    # without error feedback, which carries rounding from one tree to the next
    params["cuda_plan"] = "auto,nonquant_deterministic:on,quant_ef:off"
    params.update(boost_from_average=False, **extra)
    score = np.zeros(Y.shape)
    booster = lgb.Booster(params, lgb.Dataset(X, Y, categorical_feature=[5], params=params))
    for growth in ("oblivious", "leaf_wise", "leaf_wise", "oblivious", "leaf_wise"):
        booster.reset_parameter({"tree_growth": growth, "max_depth": 4, "num_leaves": 16})
        booster.update()
        # the same tree from a booster that never grew the other kind
        alone = lgb.train(
            {**params, "tree_growth": growth}, lgb.Dataset(X, Y, init_score=score, categorical_feature=[5]), 1
        )
        np.testing.assert_allclose(booster.predict(X), score + alone.predict(X), rtol=1e-4, atol=1e-4)
        score = booster.predict(X)


@pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="requires CUDA (set TASK=cuda)")
@pytest.mark.parametrize(
    "extra",
    [
        {"target_weights": [1.0, 2.0, 1.0, 0.5, 1.0, 1.0]},
        {"sketch_method": "random_proj", "sketch_outputs": 3},
        {"sketch_method": "random_proj", "sketch_outputs": 3, "deterministic": True},
        {"objective": "multiclass", "target_weights": [1.0, 2.0, 1.0, 0.5, 1.0, 1.0]},
        {"target_weights": [1.0, 2.0, 1.0, 0.5, 1.0, 1.0], "bagging_fraction": 0.7, "bagging_freq": 1},
        {"target_weights": [1.0, 2.0, 1.0, 0.5, 1.0, 1.0], "path_smooth": 5.0},
    ],
    ids=["weights", "sketch", "deterministic", "multiclass", "bagged", "smoothed"],
)
def test_cuda_models_with_a_refit_repeat_exactly(extra):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200000, 6)).astype(np.float32)
    # rows of very different size, so that another order of summation shows
    Y = X @ rng.normal(size=(6, 6)) * np.exp(4 * rng.normal(size=(len(X), 1)))
    labels = _labels(extra.get("objective", ""), Y)
    models = set()
    for _ in range(4):
        booster = lgb.train(_params("cuda", 6, max_depth=6, **extra), lgb.Dataset(X, labels), 5)
        models.add(booster.model_to_string().split("parameters:")[0])
    assert len(models) == 1


def _collect_leaves(node):
    if "leaf_index" in node:
        return [node]
    return _collect_leaves(node["left_child"]) + _collect_leaves(node["right_child"])


@DEVICES
def test_skewed_weights_enforce_min_data_and_min_hessian(device):
    """Exact bin row counts prevent tiny-weight bins from bypassing min_data_in_leaf / min_sum_hessian_in_leaf."""
    rng = np.random.default_rng(11)
    n = 400
    X = np.zeros((n, 3), dtype=np.float64)
    X[:, 0] = np.where(np.arange(n) < 200, 0.0, 1.0)
    X[:, 1] = np.where(np.arange(n) < 200, 0.0, np.where(np.arange(n) < 300, 0.0, 1.0))
    # Put a single tiny-weight row in (0, 1) that would round to 0 under Hessian-estimated counts.
    X[0, 1] = 1.0
    X[:, 2] = np.where(np.arange(n) < 200, 0, np.where(np.arange(n) < 300, 1, 2))
    X[0, 2] = 3
    weight = np.full(n, 10.0)
    weight[0] = 0.05
    Y = np.column_stack(
        [
            X[:, 0] * 5.0 + X[:, 1] * 3.0 + rng.normal(scale=0.1, size=n),
            -X[:, 0] * 4.0 + X[:, 1] * 2.0 + rng.normal(scale=0.1, size=n),
        ]
    )
    min_data = 5
    min_hess = 10.0
    params = _params(
        device,
        2,
        max_depth=3,
        min_data_in_leaf=min_data,
        min_sum_hessian_in_leaf=min_hess,
        min_data_per_group=1,
        max_cat_to_onehot=10,
    )
    booster = lgb.train(params, lgb.Dataset(X, Y, weight=weight, categorical_feature=[2]), 5)
    for tree in booster.dump_model()["tree_info"]:
        for leaf in _collect_leaves(tree["tree_structure"]):
            if leaf["leaf_count"] > 0:
                assert leaf["leaf_count"] >= min_data
                assert leaf["leaf_weight"] >= min_hess - 1e-9


@DEVICES
def test_multi_quantile_empty_leaves_renew_from_ancestor(device):
    """Empty leaves in multi_quantile oblivious trees inherit their nearest populated ancestor's renewed quantile."""
    rng = np.random.default_rng(17)
    # Four populated combinations: (0,0,0), (0,0,1), (1,0,0), (1,1,0).
    # With boost_from_average=True and alphas=[0.15, 0.85], q15 lies between -10 and +10 (x2 splits x0==0),
    # while q85 lies between 50 and 150 (x1 splits x0==1). Larger counts on x0==1 ensure depth 2 splits on x1
    # (creating empty (0,1)) before depth 3 splits on x2 (giving empty (0,1,0)/(0,1,1) multi-descendant ancestor x0==0).
    n_lo, n_hi = 50, 120
    X = np.vstack(
        [
            np.column_stack([np.zeros(n_lo), np.zeros(n_lo), np.zeros(n_lo)]),
            np.column_stack([np.zeros(n_lo), np.zeros(n_lo), np.ones(n_lo)]),
            np.column_stack([np.ones(n_hi), np.zeros(n_hi), np.zeros(n_hi)]),
            np.column_stack([np.ones(n_hi), np.ones(n_hi), np.zeros(n_hi)]),
        ]
    )
    y = np.concatenate(
        [
            rng.normal(-10.0, 0.2, n_lo),
            rng.normal(10.0, 0.2, n_lo),
            rng.normal(50.0, 0.2, n_hi),
            rng.normal(150.0, 0.2, n_hi),
        ]
    )
    alphas = [0.15, 0.85]
    params = _params(
        device,
        len(alphas),
        objective="multi_quantile",
        quantile_alphas=alphas,
        max_depth=3,
        learning_rate=1.0,
        min_data_in_leaf=5,
    )
    booster = lgb.train(params, lgb.Dataset(X, y), 1)
    splits = [lv[0] for lv in _splits_by_level(booster.dump_model()["tree_info"][0])]
    assert splits == [0, 2, 1]
    # (1, 0, 1) and (1, 1, 1) are empty leaves whose nearest populated ancestor is (x0 == 1),
    # which has two populated descendant leaves (1, 0, 0) and (1, 1, 0) -> multi-descendant ancestor renewal.
    # (0, 1, 0) and (0, 1, 1) are empty leaves with single-descendant ancestors (0, 0, 0) and (0, 0, 1).
    probe = np.array([[1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    pred = booster.predict(probe)
    np.testing.assert_allclose(pred[0], np.quantile(y[2 * n_lo :], alphas), atol=0.15)
    np.testing.assert_allclose(pred[1], np.quantile(y[2 * n_lo :], alphas), atol=0.15)
    np.testing.assert_allclose(pred[2], np.quantile(y[:n_lo], alphas), atol=0.15)
    np.testing.assert_allclose(pred[3], np.quantile(y[n_lo : 2 * n_lo], alphas), atol=0.15)


@pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="requires CUDA (set TASK=cuda)")
def test_weighted_multi_quantile_repeats_and_matches_cpu_on_cuda():
    """Weighted multi_quantile with tied residuals repeats bit-identically on CUDA, and continuous matches CPU."""
    rng = np.random.default_rng(23)
    n = 1200
    X = rng.integers(0, 6, size=(n, 4)).astype(np.float64)
    # Quantized integer targets create many tied residuals inside leaves.
    y_tied = (X[:, 0] * 2 + (X[:, 1] > 2) * 3 + rng.integers(0, 3, size=n)).astype(np.float64)
    weight = rng.choice([0.5, 1.0, 2.0, 4.0], size=n)
    alphas = [0.25, 0.5, 0.75]
    base = {
        "objective": "multi_quantile",
        "quantile_alphas": alphas,
        "max_depth": 4,
        "min_data_in_leaf": 10,
        "deterministic": True,
    }
    models = []
    for _ in range(4):
        m = lgb.train(_params("cuda", len(alphas), **base), lgb.Dataset(X, y_tied, weight=weight), 6)
        models.append(m.model_to_string().split("parameters:")[0])
    assert len(set(models)) == 1
    y_cont = X[:, 0] * 2 + (X[:, 1] > 2) * 3 + rng.normal(size=n)
    cpu = lgb.train(_params("cpu", len(alphas), **base), lgb.Dataset(X, y_cont, weight=weight), 6)
    cuda = lgb.train(_params("cuda", len(alphas), **base), lgb.Dataset(X, y_cont, weight=weight), 6)
    np.testing.assert_allclose(cuda.predict(X), cpu.predict(X), rtol=1e-4, atol=1e-4)


@DEVICES
def test_combined_reset_leaving_oblivious_with_missing_labels(device):
    """Switching from oblivious to leaf_wise alongside an objective parameter reset succeeds after labels gain NaN."""
    X, Y = _data(800)
    booster, data = _booster(device, X, Y)
    booster.update()
    data.set_label(_with_nan(Y))
    booster.reset_parameter({"tree_growth": "leaf_wise", "boost_from_average": False})
    booster.update()
    assert booster.num_trees() == 2
    assert np.isfinite(booster.predict(X)).all()


@pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="requires CUDA (set TASK=cuda)")
def test_sampling_parity_after_switching_growth_mode():
    """Switching leaf_wise -> oblivious keeps CPU and CUDA extra_trees / bynode sampling synchronized."""
    X, Y = _data(1000)
    base = {
        "num_leaves": 16,
        "max_depth": 4,
        "extra_trees": True,
        "feature_fraction_bynode": 0.5,
        "boost_from_average": False,
        "cuda_plan": "auto,nonquant_deterministic:on",
    }
    boosters = []
    for device in ("cpu", "cuda"):
        params = _params(device, 3, tree_growth="leaf_wise", **base)
        b = lgb.Booster(params, lgb.Dataset(X, Y, params=params))
        for _ in range(3):
            b.update()
        b.reset_parameter({"tree_growth": "oblivious", "max_depth": 4, "num_leaves": 16})
        for _ in range(3):
            b.update()
        boosters.append(b)
    np.testing.assert_allclose(boosters[1].predict(X), boosters[0].predict(X), rtol=1e-4, atol=1e-4)


@DEVICES
def test_zero_weights_and_zero_cat_smooth_are_finite(device):
    """Zero-weight categories with cat_smooth=0 must not produce NaN sort ratios or invalid memory access."""
    rng = np.random.default_rng(31)
    n = 400
    X = rng.normal(size=(n, 3))
    X[:, 2] = rng.integers(0, 12, size=n)
    Y = X[:, :2] @ rng.normal(size=(2, 3)) + rng.normal(scale=0.1, size=(n, 3))
    weight = np.ones(n)
    weight[X[:, 2] < 4] = 0.0
    params = _params(device, 3, max_depth=4, cat_smooth=0.0, max_cat_to_onehot=2, min_data_per_group=1)
    booster = lgb.train(params, lgb.Dataset(X, Y, weight=weight, categorical_feature=[2]), 4)
    pred = booster.predict(X)
    assert np.isfinite(pred).all()


@DEVICES
@pytest.mark.parametrize("objective", ["multi_regression", "multiclass", "multi_label"])
def test_one_weight_for_all_rows_does_not_change_the_categories(objective, device):
    """The gradients of softmax sum to zero over the classes, so their sum cannot order the categories."""
    X, Y = _data(3000, 4, seed=8, categories=24)
    y = _labels(objective, Y - Y.mean(axis=0))
    params = _params(
        device,
        4,
        objective=objective,
        cat_smooth=0,
        cat_l2=0,
        min_data_per_group=1,
        min_sum_hessian_in_leaf=0,
    )

    def fit(weight):
        data = lgb.Dataset(X, y, weight=np.full(len(X), weight), categorical_feature=[5])
        booster = lgb.train(params, data, 5)
        return [_splits_by_level(tree) for tree in booster.dump_model()["tree_info"]], booster.predict(X)

    levels, pred = fit(1.0)
    assert any("||" in level[1] for tree in levels for level in tree)
    for weight in (0.7, 1.1, 3.0):
        scaled_levels, scaled_pred = fit(weight)
        assert scaled_levels == levels
        np.testing.assert_allclose(scaled_pred, pred, rtol=1e-4, atol=1e-4)


@DEVICES
def test_targets_with_opposite_signs_order_the_categories(device):
    """The gradients of y and -y cancel in a sum; the categories must still be ordered by y."""
    rng = np.random.default_rng(4)
    x = rng.integers(0, 30, 3000)
    effect = rng.normal(size=30)
    y = effect[x] + 0.1 * rng.normal(size=3000)
    params = _params(device, 2, max_depth=1, cat_smooth=0, cat_l2=0, min_data_per_group=1)
    data = lgb.Dataset(x[:, None].astype(float), np.stack([y, -y], axis=1), categorical_feature=[0])
    booster = lgb.train(params, data, 1)
    level = _splits_by_level(booster.dump_model()["tree_info"][0])[0]
    chosen = np.isin(np.arange(30), [int(c) for c in level[1].split("||")])
    sizes = np.bincount(x, minlength=30)
    ratio = np.bincount(x, y, minlength=30) / sizes
    assert ratio[chosen].max() < ratio[~chosen].min() or ratio[chosen].min() > ratio[~chosen].max()


@pytest.mark.parametrize("num_saturated", [1, 2, 11, 12])
def test_saturated_multiclass_subnormal_cat_smooth_cpu_cuda_parity(num_saturated):
    """Zero-hessian saturated multiclass categories with subnormal cat_smooth=1e-308 overflow grad/denom to +/-inf.

    Both CPU and CUDA must handle non-finite ratios deterministically with strict weak ordering and exact parity.
    """
    rng = np.random.default_rng(42)
    n, num_classes, num_cats = 2000, 4, 12
    cat = rng.integers(0, num_cats, size=n)
    X = cat[:, None].astype(float)
    y = (cat % num_classes).astype(int)
    init_score = np.zeros((n, num_classes), dtype=np.float64)
    for c in range(num_saturated):
        mask = cat == c
        init_score[mask, (c + 1) % num_classes] = 1000.0
        init_score[mask, c % num_classes] = -1000.0

    devices = ["cpu", "cuda"] if os.environ.get("TASK", "") == "cuda" else ["cpu"]
    results = {}
    for device in devices:
        params = _params(
            device,
            num_classes,
            objective="multiclass",
            max_depth=3,
            min_data_in_leaf=5,
            min_data_per_group=1,
            min_sum_hessian_in_leaf=0.0,
            max_cat_to_onehot=2,
            cat_smooth=1e-308,
            cat_l2=0.0,
        )
        ds = lgb.Dataset(X, y, categorical_feature=[0], init_score=init_score.ravel(order="F"))
        booster = lgb.train(params, ds, 2)
        pred = booster.predict(X)
        assert np.isfinite(pred).all()
        levels = [_splits_by_level(tree) for tree in booster.dump_model()["tree_info"]]
        results[device] = (levels, pred)

    if "cuda" in results:
        assert results["cuda"][0] == results["cpu"][0]
        np.testing.assert_allclose(results["cuda"][1], results["cpu"][1], rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="requires CUDA")
@pytest.mark.parametrize("objective", ["multi_regression", "multiclass", "multi_label"])
def test_mixed_numerical_and_categorical_cpu_cuda_parity(objective):
    """Separating numerical and categorical GPU search paths must preserve exact CPU/CUDA parity."""
    rng = np.random.default_rng(19)
    n, num_targets = 2500, 4
    X_num = rng.normal(size=(n, 8))
    X_num[rng.random((n, 8)) < 0.05] = np.nan
    X_cat1 = rng.integers(0, 20, size=(n, 1)).astype(float)
    X_cat2 = rng.integers(0, 3, size=(n, 1)).astype(float)
    X = np.hstack([X_num, X_cat1, X_cat2])
    Y = (
        np.nan_to_num(X_num) @ rng.normal(size=(8, num_targets))
        + rng.normal(scale=2.0, size=(20, num_targets))[X_cat1[:, 0].astype(int)]
        + rng.normal(scale=1.5, size=(3, num_targets))[X_cat2[:, 0].astype(int)]
        + rng.normal(scale=0.3, size=(n, num_targets))
    )
    y = _labels(objective, Y)
    models = {}
    for device in ("cpu", "cuda"):
        params = _params(
            device,
            num_targets,
            objective=objective,
            max_depth=4,
            max_cat_to_onehot=4,
            min_data_per_group=2,
            cat_smooth=1.0,
            cat_l2=2.0,
        )
        ds = lgb.Dataset(X, y, categorical_feature=[8, 9])
        bst = lgb.train(params, ds, 4)
        models[device] = ([_splits_by_level(t) for t in bst.dump_model()["tree_info"]], bst.predict(X))
    assert models["cuda"][0] == models["cpu"][0]
    np.testing.assert_allclose(models["cuda"][1], models["cpu"][1], rtol=1e-4, atol=1e-4)
