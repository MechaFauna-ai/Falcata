"""lambda_l1, max_delta_step, path_smooth, extra_trees, feature_fraction_bynode and post_prune_gamma on vector leaves.

The expected trees come from ``grow_reference``, a brute-force learner written from the formulas: it scores every
partition of every node on raw rows, with no histograms and no code shared with the library.
"""

import math
import os
from dataclasses import dataclass, field

import numpy as np
import pytest

import falcata as flc

IS_CUDA = os.environ.get("TASK") == "cuda"
DEVICES = ["cpu", "cuda"] if IS_CUDA else ["cpu"]
EPS = 1e-15
MASK64 = (1 << 64) - 1


# ---- the stateless draws ------------------------------------------------------------------------------------------


def _mix(z):
    z = (z + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def _root_key(tree_index):
    return _mix(tree_index ^ 0x3C6EF372FE94F82B)


def _child_keys(key):
    return _mix(key ^ 0x6A09E667F3BCC908), _mix(key ^ 0xBB67AE8584CAA73B)


def _extra_draw(extra_seed, key, feature, n):
    if n <= 0:
        return 0
    z = _mix(_mix(key ^ _mix(extra_seed ^ 0xA54FF53A5F1D36F1)) ^ feature)
    return ((z >> 32) * n) >> 32


class _Subset:
    """cat_random_search: one trial's draw (vector_leaf_key::CategorySubset)."""

    def __init__(self, extra_seed, key, feature, trial):
        seeded = _mix(_mix(key ^ _mix(extra_seed ^ 0xA54FF53A5F1D36F1)) ^ feature)
        self.state = _mix(seeded ^ (trial + 0x510E527FADE682D1))

    def next(self, n):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        return ((_mix(self.state) >> 32) * n) >> 32

    def pick(self, items, max_size):
        need, chosen = 1 + self.next(max_size), []
        for i, item in enumerate(items):
            if len(chosen) < need and self.next(len(items) - i) < need - len(chosen):
                chosen.append(item)
        return chosen


def _node_features(seed, key, num_features, fraction, allowed=None):
    """The features ColSampler::GetByNodeKeyed samples for a node (out of ``allowed``, sorted, if given)."""
    count = max(int(num_features * fraction + 0.5), 1)
    if allowed is not None:
        if count >= len(allowed) or fraction >= 1.0:
            return set(allowed)
        return {allowed[i] for i in _sample(seed, key, len(allowed), count)}
    if count >= num_features:
        return set(range(num_features))
    return _sample(seed, key, num_features, count)


def _sample(seed, key, num_features, count):
    x = _mix(_mix(seed) ^ key) >> 32
    if count > 1 and count > num_features / math.log2(count):
        sampled = set()
        for i in range(num_features):
            x = (214013 * x + 2531011) & 0xFFFFFFFF
            if ((x >> 16) & 0x7FFF) / 32768.0 < (count - len(sampled)) / (num_features - i):
                sampled.add(i)
        return sampled
    sampled = set()
    for r in range(num_features - count, num_features):
        x = (214013 * x + 2531011) & 0xFFFFFFFF
        v = (x & 0x7FFFFFFF) % (r + 1)
        sampled.add(r if v in sampled else v)
    return sampled


# ---- the brute-force learner --------------------------------------------------------------------------------------

DEFAULTS = {
    "lambda_l1": 0.0,
    "lambda_l2": 0.0,
    "max_delta_step": 0.0,
    "path_smooth": 0.0,
    "extra_trees": False,
    "extra_seed": 6,
    "feature_fraction_bynode": 1.0,
    "feature_fraction_seed": 2,
    "post_prune_gamma": 0.0,
    "min_gain_to_split": 0.0,
    "min_data_in_leaf": 20,
    "min_sum_hessian_in_leaf": 1e-3,
    "num_leaves": 31,
    "max_depth": -1,
    "learning_rate": 0.1,
    "cat_l2": 10.0,
    "cat_smooth": 10.0,
    "max_cat_to_onehot": 4,
    "max_cat_threshold": 32,
    "min_data_per_group": 100,
    "monotone_constraints": None,
    "monotone_penalty": 0.0,
    "interaction_constraints": None,
    "cat_random_search": 0,
    "missing_value_policy": "default_direction",
    "missing_imputation_seed": 29,
}


def _output(g, h, l2, count, parent, p):
    labelled = np.broadcast_to(np.asarray(h) > 0, np.shape(g))  # h may be one Hessian per target: 0 = no label
    out = -np.sign(g) * np.maximum(np.abs(g) - p["lambda_l1"], 0.0) / np.where(labelled, h + l2, 1.0)
    if p["max_delta_step"] > 0:
        out = np.clip(out, -p["max_delta_step"], p["max_delta_step"])
    if p["path_smooth"] > EPS:
        weight = count / p["path_smooth"]
        return np.where(labelled, out * weight / (weight + 1) + parent / (weight + 1), parent)
    return np.where(labelled, out, 0.0)


def _gain_at(g, h, l2, out, p):
    shrunk = np.sign(g) * np.maximum(np.abs(g) - p["lambda_l1"], 0.0)
    gains = np.where(np.asarray(h) > 0, -(2.0 * shrunk * out + (h + l2) * out * out), 0.0)
    return float(np.sum(gains if p.get("target_weights") is None else gains * p["target_weights"]))


def _gain(g, h, l2, count, parent, p):
    return _gain_at(g, h, l2, _output(g, h, l2, count, parent, p), p)


@dataclass(eq=False)
class _Node:
    rows: np.ndarray
    key: int
    depth: int
    output: np.ndarray
    split: tuple = None
    split_on: tuple = None  # (feature, monotone direction, targets it orders), with constraints
    left: "_Node" = None
    right: "_Node" = None
    gain: float = field(default=-np.inf)
    low: float = -np.inf  # monotone bounds of the outputs (per target below the first constrained split)
    high: float = np.inf
    branch: frozenset = frozenset()  # the features split on above the node
    tree_index: int = 0

    def leaves(self):
        return [self] if self.left is None else self.left.leaves() + self.right.leaves()


def _imputed_bin(position, hess, num_values, tree_index, feature, p):
    """The bin that stands for the node's missing values: the mean one, or one drawn like an observed row."""
    observed = (position >= 0) & (hess > 0)  # a row without any label does not count
    if p["missing_value_policy"] == "local_imputation":
        return np.average(position[observed], weights=hess[observed]) - 1e-9
    first, last = position[observed].min(), position[observed].max()
    signature = (int((hess > 0).sum()) << 20) ^ (int(first + 1) << 10) ^ int(last + 1)
    z = (p["missing_imputation_seed"] << 32) ^ ((tree_index * 0x9E3779B97F4A7C15) & MASK64)
    z = _mix(z ^ ((signature * 0x517CC1B727220A95) & MASK64) ^ feature)
    share = np.cumsum(np.bincount(position[observed], hess[observed], num_values))
    return int(np.argmax(share >= (z >> 11) / 2.0**53 * share[-1]))


def _vector_cat_sort_keys(vals):
    """Exact reference for ComputeVectorCatSortKeysCPU (first principal direction of per-category mean gradients)."""
    vals = np.asarray(vals, dtype=np.float64)
    n_cats, k = vals.shape
    if k <= 1:
        return vals[:, 0]
    finite = np.all(np.isfinite(vals), axis=1)
    if finite.sum() <= 1:
        return np.where(finite, 0.0, np.nan)
    centered = vals[finite] - vals[finite].mean(axis=0, keepdims=True)
    max_abs = float(np.max(np.abs(centered)))
    if not (max_abs > 0.0) or not np.isfinite(max_abs):
        return np.where(finite, 0.0, np.nan)
    scaled = centered / max_abs
    cov = scaled.T @ scaled
    diag = np.diag(cov)
    max_diag = float(np.max(diag))
    if not (max_diag > 0.0):
        u = np.zeros(k, dtype=np.float64)
        u[0] = 1.0
    else:
        k_max = int(np.flatnonzero(diag >= (1.0 - 1e-3) * max_diag)[0])
        zero_tol = 1e-6 * max_diag
        signs = np.where(cov[:, k_max] < -zero_tol, -1.0, 1.0)
        u = signs * (1.0 + 1e-3 * np.arange(k, dtype=np.float64))
        u /= np.linalg.norm(u)
        for _ in range(12):
            w = cov @ u
            wn = float(np.linalg.norm(w))
            if not (wn > 0.0):
                break
            u = w / wn
        max_u = float(np.max(np.abs(u)))
        if max_u > 0.0:
            for idx in range(k):
                if abs(u[idx]) >= (1.0 - 1e-3) * max_u:
                    if u[idx] < 0.0:
                        u = -u
                    break
    out = np.full(n_cats, np.nan, dtype=np.float64)
    out[finite] = centered @ u
    return out


def _candidates(x, bins, is_cat, grad, hess, feature, key, tree_index, p):
    """Yield (left mask, l2) of every partition of the node the learner may choose for one feature."""
    n = len(x)
    if not is_cat:
        has_nan_bin = bool(bins["nan"])
        num_bin = len(bins["values"]) + has_nan_bin
        drawn = _extra_draw(p["extra_seed"], key, feature, num_bin - 2) if p["extra_trees"] else None
        missing = np.isnan(x)
        if has_nan_bin and p["missing_value_policy"] != "default_direction":
            position = np.where(missing, -1, np.searchsorted(bins["values"], np.where(missing, 0, x)))
            seen = position[(position >= 0) & (hess > 0)]
            if num_bin <= 2 or len(seen) == 0:
                return
            imputed = _imputed_bin(position, hess, len(bins["values"]), tree_index, feature, p)
            for t in range(num_bin - 2):
                below = (position >= 0) & (position <= t)
                if (drawn is None or t == drawn) and seen.min() <= t < seen.max():
                    yield below | missing if t >= imputed else below, p["lambda_l2"]
            return
        for t, value in enumerate(bins["values"]):
            if drawn is not None and t != drawn:
                continue
            below = x <= value
            yield below | missing, p["lambda_l2"]
            if has_nan_bin:
                yield below, p["lambda_l2"]
        return
    cats = bins["cats"]
    if len(cats) + 1 <= p["max_cat_to_onehot"]:
        drawn = _extra_draw(p["extra_seed"], key, feature, len(cats)) if p["extra_trees"] else None
        for i, c in enumerate(cats):
            if drawn is None or i == drawn:
                yield x == c, p["lambda_l2"]
        return
    valid_cats = []
    cat_vecs = []
    planes = grad if p.get("target_weights") is None else grad * np.sqrt(p["target_weights"])  # as they are searched
    for c in cats:
        rows = x == c
        denom = hess[rows].sum() + p["cat_smooth"]
        if rows.sum() >= p["cat_smooth"] and denom > 0.0:
            valid_cats.append((c, int(rows.sum())))
            cat_vecs.append(planes[rows].sum(axis=0) / denom)
    if p["cat_random_search"] > 0:
        max_size = min(p["max_cat_threshold"], (len(valid_cats) + 1) // 2)
        for trial in range(p["cat_random_search"] if valid_cats else 0):
            subset = _Subset(p["extra_seed"], key, feature, trial).pick([c for c, _ in valid_cats], max_size)
            left = np.isin(x, subset)
            if min(left.sum(), n - left.sum()) >= p["min_data_per_group"]:
                yield left, p["lambda_l2"] + p["cat_l2"]
        return
    if not valid_cats:
        return
    keys = _vector_cat_sort_keys(cat_vecs)
    stats = [(float(k), c, cnt) for k, (c, cnt) in zip(keys, valid_cats, strict=True)]
    stats.sort(key=lambda s: s[0])
    limit = min(len(stats), p["max_cat_threshold"], (len(stats) + 1) // 2)
    drawn = _extra_draw(p["extra_seed"], key, feature, limit - 1) if p["extra_trees"] else None
    for order in (stats, stats[::-1]):
        count = accepted = 0
        for i in range(limit):
            count += order[i][2]
            if count < p["min_data_in_leaf"]:
                continue
            if n - count < max(p["min_data_in_leaf"], p["min_data_per_group"]):
                break
            if count - accepted < p["min_data_per_group"]:
                continue
            accepted = count
            if drawn is None or i == drawn:
                yield np.isin(x, [s[1] for s in order[: i + 1]]), p["lambda_l2"] + p["cat_l2"]


def _wrong_order(left, right, direction):
    """Equal outputs (up to rounding) are out of order too: they are never better than the node's one output."""
    return direction != 0 and ((right - left) * direction < 0 or np.isclose(left, right, rtol=1e-12, atol=0))


def _try_monotone_split(node, feature, direction, mask, l2, left, right, is_cat, p):
    """Score one split target by target: a target the split would put in the wrong order keeps the node's output.

    A target of which one child has no label is not ordered there and leaves the other child's bounds alone; the
    Hessians in ``left`` and ``right`` are per target (0: no label).
    """
    num_targets = len(left[0])
    weights = np.ones(num_targets) if p.get("target_weights") is None else np.asarray(p["target_weights"])
    p = {**p, "target_weights": None}  # a weight multiplies its target's gain, and nothing else
    left_hess, right_hess = (np.broadcast_to(side[1], num_targets) for side in (left, right))
    ordered = (left_hess > 0) == (right_hess > 0)
    outputs = np.empty((num_targets, 2))
    target_gains, differ = [], False
    for t in range(num_targets):
        parent, low, high = (np.broadcast_to(v, num_targets)[t] for v in (node.output, node.low, node.high))
        l_free = float(_output(left[0][t], left_hess[t], l2, left[2], parent, p))
        r_free = float(_output(right[0][t], right_hess[t], l2, right[2], parent, p))
        l_out, r_out = (min(max(out, low), high) for out in (l_free, r_free))
        if ordered[t] and _wrong_order(l_out, r_out, direction):
            outputs[t] = parent
            continue
        outputs[t] = l_out, r_out
        if weights[t] == 0 or left_hess[t] + right_hess[t] == 0:
            continue
        if (ordered[t] or direction == 0) and not np.isclose(l_out, r_out, rtol=1e-12, atol=0):
            differ = True
        G, H, n = left[0][t] + right[0][t], left_hess[t] + right_hess[t], left[2] + right[2]
        if is_cat and p["path_smooth"] > EPS:
            before = _gain_at(G, H, p["lambda_l2"], parent, p)
        else:
            before = _gain(G, H, p["lambda_l2"], n, parent, p)
        after = _gain_at(left[0][t], left_hess[t], l2, l_out, p) + _gain_at(right[0][t], right_hess[t], l2, r_out, p)
        clipped = (left_hess[t] > 0 and l_out != l_free) or (right_hess[t] > 0 and r_out != r_free)
        if clipped and (after < before or np.isclose(l_out, r_out, rtol=1e-12, atol=0)):
            continue  # a target at a bound never counts against a split, nor for one that gives it one output
        target_gains.append(weights[t] * (after - before))
    if not target_gains or not differ:
        return
    # min_gain_to_split comes off before monotone_penalty scales the gain
    gain = sum(target_gains) - p["min_gain_to_split"]
    if gain <= 1e-9:
        return
    if direction != 0:
        depth, penalty = node.depth, p["monotone_penalty"]
        if penalty >= depth + 1:
            gain *= EPS
        elif penalty <= 1:
            gain *= 1 - penalty / 2**depth + EPS
        else:
            gain *= 1 - 2 ** (penalty - 1 - depth) + EPS
    if gain > node.gain * (1 + 1e-12):
        node.gain = gain
        node.split = (mask, outputs[:, 0], outputs[:, 1])
        node.split_on = (feature, direction, ordered)


def _find_split(node, X, bins, cat, grad, hess, p, own):
    rows = node.rows
    G, H, n = grad[rows].sum(0), hess[rows].sum(), len(rows)
    H_own = H if own is None else own[rows].sum(0)
    features = range(X.shape[1])
    if p["interaction_constraints"] is not None:
        allowed = set(node.branch).union(*(c for c in p["interaction_constraints"] if node.branch <= set(c)))
        fraction = p["feature_fraction_bynode"]
        features = _node_features(p["feature_fraction_seed"], node.key, X.shape[1], fraction, sorted(allowed))
    elif p["feature_fraction_bynode"] < 1.0:
        features = _node_features(p["feature_fraction_seed"], node.key, X.shape[1], p["feature_fraction_bynode"])
    for f in sorted(features):
        x = X[rows, f]
        for mask, l2 in _candidates(x, bins[f], f in cat, grad[rows], hess[rows], f, node.key, node.tree_index, p):
            nl = int(mask.sum())
            hl = hess[rows][mask].sum()
            if min(nl, n - nl) < p["min_data_in_leaf"] or min(hl, H - hl) < p["min_sum_hessian_in_leaf"]:
                continue
            gl = grad[rows][mask].sum(0)
            hl, hr = (hl, H - hl) if own is None else (own[rows][mask].sum(0), own[rows][~mask].sum(0))
            if p["monotone_constraints"] is not None:
                direction = 0 if f in cat else p["monotone_constraints"][f]
                _try_monotone_split(node, f, direction, mask, l2, (gl, hl, nl), (G - gl, hr, n - nl), f in cat, p)
                continue
            if f in cat and p["path_smooth"] > EPS:
                parent_gain = _gain_at(G, H_own, p["lambda_l2"], node.output, p)
            else:
                parent_gain = _gain(G, H_own, p["lambda_l2"], n, node.output, p)
            gain = _gain(gl, hl, l2, nl, node.output, p) + _gain(G - gl, hr, l2, n - nl, node.output, p) - parent_gain
            outputs = (_output(gl, hl, l2, nl, node.output, p), _output(G - gl, hr, l2, n - nl, node.output, p))
            voters = slice(None) if p.get("target_weights") is None else np.asarray(p["target_weights"]) > 0
            if p["max_delta_step"] > 0 and np.allclose(outputs[0][voters], outputs[1][voters], rtol=1e-12, atol=0):
                continue  # everything at the cap: only rounding can make the gain positive
            if gain > p["min_gain_to_split"] and gain > node.gain * (1 + 1e-12):
                node.gain = gain
                node.split = (
                    mask,
                    _output(gl, hl, l2, nl, node.output, p),
                    _output(G - gl, hr, l2, n - nl, node.output, p),
                )


def _split_node(node, p):
    """Give the node the children of its split, with their outputs, keys and constraints."""
    mask, left_out, right_out = node.split
    left_key, right_key = _child_keys(node.key)
    node.left = _Node(node.rows[mask], left_key, node.depth + 1, left_out)
    node.right = _Node(node.rows[~mask], right_key, node.depth + 1, right_out)
    if p["monotone_constraints"] is None:
        return
    feature, direction, ordered = node.split_on
    node.left.branch = node.right.branch = node.branch | {feature}
    node.left.low = node.right.low = node.low
    node.left.high = node.right.high = node.high
    if direction != 0:
        middle = (left_out + right_out) / 2
        below, above = (node.left, node.right) if direction > 0 else (node.right, node.left)
        below.high = np.where(ordered, np.minimum(node.high, middle), node.high)
        above.low = np.where(ordered, np.maximum(node.low, middle), node.low)


def grow_reference(X, bins, cat, grad, hess, tree_index, params, own=None):
    """Return the root of the tree a vector-leaf learner must grow on (grad[n, T], shared hess[n]).

    own[n, T]: with missing labels, the targets' own Hessians, for their gains and outputs; leaf limits use the shared.
    """
    p = {**DEFAULTS, **params}
    if p["interaction_constraints"] is not None and p["monotone_constraints"] is None:
        p["monotone_constraints"] = [0] * X.shape[1]
    G, H = grad.sum(0), hess.sum()
    root = _Node(np.arange(len(X)), _root_key(tree_index), 0, None, tree_index=tree_index)
    root.output = _output(G, H if own is None else own.sum(0), p["lambda_l2"], len(X), 0.0, {**p, "path_smooth": 0.0})
    _find_split(root, X, bins, cat, grad, hess, p, own)
    leaves = [root]
    while len(leaves) < p["num_leaves"]:
        best = max(leaves, key=lambda leaf: leaf.gain)
        if best.split is None:
            break
        _split_node(best, p)
        best.left.tree_index = best.right.tree_index = tree_index
        leaves.remove(best)
        for child in (best.left, best.right):
            if (p["max_depth"] <= 0 or child.depth < p["max_depth"]) and len(child.rows) >= 2 * p["min_data_in_leaf"]:
                _find_split(child, X, bins, cat, grad, hess, p, own)
            leaves.append(child)

    def prune(node):
        if node.left is None:
            return
        prune(node.left)
        prune(node.right)
        if node.left.left is None and node.right.left is None and node.gain < p["post_prune_gamma"]:
            node.left = node.right = None

    if p["post_prune_gamma"] > 0:
        prune(root)
    return root


STUMP_OPTIONS = ("lambda_l1", "max_delta_step", "path_smooth", "extra_trees", "post_prune_gamma", "cat_random_search")


def reference_train(X, Y, weight, cat, params, rounds, booster, start=None, first_tree=0):
    """Boost ``grow_reference`` on the L2 objective; only the bin layout is read from the booster."""
    infos = next(s for s in booster.model_to_string().splitlines() if s.startswith("feature_infos="))
    infos = infos[len("feature_infos=") :].split(" ")
    bins = []
    for f in range(X.shape[1]):
        if f in cat:
            bins.append({"cats": [int(c) for c in infos[f].split(":") if int(c) >= 0]})
        else:
            finite = X[~np.isnan(X[:, f]), f]
            bins.append({"values": np.unique(finite), "nan": len(finite) < len(X)})
    pred = np.zeros(Y.shape) if start is None else start.copy()
    leaves = []
    hess = np.ones(len(X)) if weight is None else weight.astype(np.float64)
    lr = {**DEFAULTS, **params}["learning_rate"]
    for i in range(first_tree, first_tree + rounds):
        grad = ((pred - Y) * hess[:, None]).astype(np.float32).astype(np.float64)
        root = grow_reference(X, bins, cat, grad, hess, i, params)
        if root.left is None:
            # boosting drops a tree without a split and goes on; as the first tree it stays, and these options make it
            # the targets' averages, as with scalar trees
            if not leaves and i == 0:
                leaves.append(1)
                constrained = any(params.get("monotone_constraints") or ()) or params.get("interaction_constraints")
                sampled = params.get("feature_fraction_bynode", 1.0) < 1.0
                imputed = params.get("missing_value_policy", "default_direction") != "default_direction"
                if any(params.get(k, 0) > 0 for k in STUMP_OPTIONS) or sampled or constrained or imputed:
                    pred += np.average(Y, axis=0, weights=hess)
            continue
        for leaf in root.leaves():
            pred[leaf.rows] += lr * leaf.output
        leaves.append(len(root.leaves()))
    return pred, leaves


# ---- data and training --------------------------------------------------------------------------------------------


def make_data(seed, n=500, num_features=5, num_targets=3, nan=True, cat=(), num_cats=7, num_values=12, zeros=0.0):
    """Features with few distinct values, so that each value is a bin of its own; targets without ties."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, num_values, size=(n, num_features)).astype(np.float64)
    if zeros > 0:
        X[rng.random(X.shape) < zeros] = 0.0  # a feature whose most frequent bin is the first one
    for f in cat:
        X[:, f] = rng.integers(0, num_cats, size=n)
    W = rng.normal(size=(num_features, num_targets))
    Y = np.sin(X / 3.0) @ W + 0.3 * X[:, [0]] * (X[:, [1]] > 5) + rng.normal(scale=0.5, size=(n, num_targets))
    if nan:
        for f in range(num_features):
            if f not in cat:
                X[rng.random(n) < 0.08, f] = np.nan
    return X, Y.astype(np.float32).astype(np.float64)


def to_classes(Y):
    return np.argmax((Y - Y.mean(0)) / Y.std(0), axis=1)


def train(device, X, Y, params, rounds=3, cat=(), weight=None, callbacks=None, keep_data=False):
    p = {
        "objective": "multi_regression",
        "tree_mode": "vector_leaf",
        "num_class": Y.shape[1] if Y.ndim == 2 else 1,
        "device_type": device,
        "boost_from_average": False,
        "min_data_in_bin": 1,
        "feature_pre_filter": False,
        "num_threads": 2,
        "verbosity": -1,
        **{k: DEFAULTS[k] for k in ("extra_seed", "feature_fraction_seed")},
        **params,
    }
    if device == "cuda":
        p.setdefault("quant_mode", "none")
        p.setdefault("cuda_plan", "auto,nonquant_deterministic:on")
    ds = flc.Dataset(X, label=Y, weight=weight, categorical_feature=list(cat), params={"min_data_in_bin": 1})
    return flc.train(p, ds, num_boost_round=rounds, callbacks=callbacks, keep_training_booster=keep_data)


def leaves_per_tree(booster):
    return [t["num_leaves"] for t in booster.dump_model()["tree_info"]]


def assert_same_structure(a, b):
    ta = [
        s for s in a.model_to_string().splitlines() if s.startswith(("split_feature=", "threshold=", "cat_threshold="))
    ]
    tb = [
        s for s in b.model_to_string().splitlines() if s.startswith(("split_feature=", "threshold=", "cat_threshold="))
    ]
    assert ta == tb


def split_gains(node):
    if "split_gain" not in node:
        return []
    return [node["split_gain"], *split_gains(node["left_child"]), *split_gains(node["right_child"])]


# Once max_delta_step caps every output of a node, its splits gain exactly nothing and rounding (about 1e-13) would
# decide between them; a small min_gain_to_split keeps such splits out of the comparisons.
OPTIONS = {
    "l1": {"lambda_l1": 12.0},
    "smooth": {"path_smooth": 25.0},
    "max_delta": {"max_delta_step": 0.4, "min_gain_to_split": 1e-3},
    "extra": {"extra_trees": True},
    "bynode": {"feature_fraction_bynode": 0.5},
    "prune": {"post_prune_gamma": 12.0},
    "all": {
        "lambda_l1": 3.0,
        "lambda_l2": 2.0,
        "path_smooth": 8.0,
        "max_delta_step": 1.5,
        "min_gain_to_split": 1e-3,
        "extra_trees": True,
        "feature_fraction_bynode": 0.6,
        "post_prune_gamma": 4.0,
    },
}


def check_against_reference(device, seed, params, cat=(), nan=True, weighted=False, rounds=3, **data):
    X, Y = make_data(seed, cat=cat, nan=nan, **data)
    weight = None
    if weighted:
        # one weight for every row keeps the learner's estimated bin counts exact
        weight = np.full(len(X), 0.75, dtype=np.float32)
    bst = train(device, X, Y, params, rounds, cat, weight)
    expected, expected_leaves = reference_train(X, Y, weight, cat, params, rounds, bst)
    assert leaves_per_tree(bst) == expected_leaves
    np.testing.assert_allclose(bst.predict(X), expected, rtol=2e-5, atol=2e-5)
    return bst


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("growth", [{"num_leaves": 9}, {"num_leaves": 16, "max_depth": 4}], ids=["leaves", "depth"])
@pytest.mark.parametrize("name", list(OPTIONS))
def test_matches_brute_force_reference(name, growth, device):
    check_against_reference(device, 3, {**OPTIONS[name], **growth})


WEIGHTS = [2.5, 0.3, 0.0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(OPTIONS))
def test_target_weights_match_brute_force_reference(name, device):
    """A weight multiplies its target's gain; the options keep acting on the target's own gradients and outputs."""
    params = {**OPTIONS[name], "num_leaves": 9}
    bst = check_against_reference(device, 3, {**params, "target_weights": WEIGHTS})
    X, Y = make_data(3)
    unweighted = train(device, X, Y, params)
    assert bst.model_to_string().split("\nparameters:")[0] != unweighted.model_to_string().split("\nparameters:")[0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["l1", "max_delta", "smooth", "all"])
def test_target_weights_with_categorical_features(name, device):
    # cat_l2=0: with target_weights the leaves are refitted, and the refit has no cat_l2
    params = {**OPTIONS[name], "num_leaves": 9, "min_data_per_group": 10, "cat_l2": 0.0, "cat_smooth": 5.0}
    check_against_reference(device, 5, {**params, "target_weights": WEIGHTS}, cat=(1, 3), num_cats=9)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["l1", "max_delta", "smooth"])
def test_target_weights_follow_the_sketched_targets(name, device):
    """top_k keeps the two targets with a weight, so each kept plane must use the weight of the target it holds."""
    params = {**OPTIONS[name], "num_leaves": 9, "target_weights": [0.0, 3.0, 0.0, 0.4]}
    sketch = {"sketch_method": "top_k", "sketch_outputs": 2}
    check_against_reference(device, 19, {**params, **sketch}, num_targets=4)


def _rows_below(node, leaf):
    if "leaf_index" in node:
        return np.flatnonzero(leaf == node["leaf_index"])
    return np.concatenate([_rows_below(node["left_child"], leaf), _rows_below(node["right_child"], leaf)])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weights", [None, WEIGHTS], ids=["unweighted", "weighted"])
@pytest.mark.parametrize("name", ["l1", "smooth", "max_delta", "all"])
@pytest.mark.parametrize("from_average", [False, True])
def test_missing_labels_in_regularized_leaves(from_average, name, weights, device):
    """Every target's leaf value comes from its own labels; without any in a leaf, path_smooth gives the parent's."""
    X, Y = make_data(31, n=900)
    rng = np.random.default_rng(31)
    Y[rng.random(Y.shape) < 0.2] = np.nan
    Y[np.nan_to_num(X[:, 0]) <= 5, 1] = np.nan
    params = {**OPTIONS[name], "num_leaves": 14, "learning_rate": 1.0, "boost_from_average": from_average}
    if weights is not None:
        params["target_weights"] = weights
    p = {**DEFAULTS, **params, "post_prune_gamma": 0.0}
    bst = train(device, X, Y, params, rounds=1)
    start = np.nanmean(Y, axis=0) if from_average else np.zeros(3)
    labelled = ~np.isnan(Y)
    grad = np.where(labelled, start - np.nan_to_num(Y), 0.0)
    leaf = bst.predict(X, pred_leaf=True).reshape(-1)
    expected = np.empty(Y.shape)
    unlabelled_leaves = 0

    def walk(node, parent):
        nonlocal unlabelled_leaves
        rows = _rows_below(node, leaf)
        out = np.zeros(3)
        for t in range(3):
            count = int(labelled[rows, t].sum())
            q = p if parent is not None else {**p, "path_smooth": 0.0}
            above = 0.0 if parent is None else parent[t]
            if count > 0:
                out[t] = _output(grad[rows, t].sum(), count, p["lambda_l2"], count, above, q)
            elif q["path_smooth"] > 0:
                out[t] = above
        if "leaf_index" in node:
            unlabelled_leaves += int((labelled[rows].sum(0) == 0).any())
            expected[rows] = start + out
        else:
            walk(node["left_child"], out)
            walk(node["right_child"], out)

    walk(bst.dump_model()["tree_info"][0]["tree_structure"], None)
    assert leaves_per_tree(bst)[0] > 3
    assert unlabelled_leaves > 0
    np.testing.assert_allclose(bst.predict(X), expected, rtol=2e-5, atol=2e-5)


def _check_masked_splits(device, X, Y, params, cat=()):
    """Check one tree against the brute-force search that scores every target with its own labelled rows.

    Every split must reach the best gain for its rows, and the leaf with the best gain must be split first. (Partitions
    with equal gains are common: a row without labels of the targets that gain can go to either side.)
    """
    bst = train(device, X, Y, params, 1, cat)
    p = {**DEFAULTS, **params}
    labelled = ~np.isnan(Y)
    own = labelled.astype(np.float64)
    hess = np.average(labelled, axis=1, weights=params.get("target_weights"))
    bins = [{"values": np.unique(x[~np.isnan(x)]), "nan": bool(np.isnan(x).any())} for x in X.T]
    infos = next(line for line in bst.model_to_string().splitlines() if line.startswith("feature_infos=")).split(" ")
    for f in cat:
        bins[f] = {"cats": [int(c) for c in infos[f].split("=")[-1].split(":") if int(c) >= 0]}
    grad = np.where(labelled, -np.nan_to_num(Y), 0.0)
    leaf = bst.predict(X, pred_leaf=True).reshape(-1)
    no_output = np.zeros(Y.shape[1])
    split_gains, leaf_gains = {}, []

    def gain_of(rows, extra_l2=0.0):
        return _gain(grad[rows].sum(0), own[rows].sum(0), p["lambda_l2"] + extra_l2, len(rows), no_output, p)

    def walk(node, parent_split, key):
        rows = _rows_below(node, leaf) if parent_split >= 0 else np.arange(len(X))
        best = _Node(rows, key, 0, no_output)
        _find_split(best, X, bins, cat, grad, hess, p, own)
        if "left_child" not in node:
            leaf_gains.append((parent_split, best.gain))
            return
        left, right = _rows_below(node["left_child"], leaf), _rows_below(node["right_child"], leaf)
        extra_l2 = p["cat_l2"] if node["split_feature"] in cat else 0.0
        gain = gain_of(left, extra_l2) + gain_of(right, extra_l2) - gain_of(rows)
        np.testing.assert_allclose(gain, best.gain, rtol=1e-6, atol=1e-9)
        split_gains[node["split_index"]] = gain
        left_key, right_key = _child_keys(key)
        walk(node["left_child"], node["split_index"], left_key)
        walk(node["right_child"], node["split_index"], right_key)

    walk(bst.dump_model()["tree_info"][0]["tree_structure"], -1, _root_key(0))
    for parent_split, gain in leaf_gains:
        later = [g for index, g in split_gains.items() if index > parent_split]
        if len(leaf_gains) == params["num_leaves"]:
            assert all(g >= gain * (1 - 1e-6) for g in later)
        else:
            assert gain == -np.inf  # nothing left to split
    return len(leaf_gains)


def _mask_by_feature(rng, X, Y):
    """Remove labels at random, and those of some targets where a feature is small (or missing)."""
    Y = Y.copy()
    Y[rng.random(Y.shape) < rng.choice([0.0, 0.1, 0.3])] = np.nan
    for t in range(1, Y.shape[1]):
        if t == 1 or rng.random() < 0.5:
            Y[np.nan_to_num(X[:, int(rng.integers(X.shape[1]))]) <= int(rng.integers(3, 9)), t] = np.nan
    return Y


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weights", [None, WEIGHTS], ids=["unweighted", "weighted"])
@pytest.mark.parametrize("by_feature", [False, True])
@pytest.mark.parametrize("name", ["plain", "l1", "max_delta"])
def test_missing_labels_split_as_the_reference(name, by_feature, weights, device):
    X, Y = make_data(43, n=900)
    rng = np.random.default_rng(43)
    Y = _mask_by_feature(rng, X, Y) if by_feature else np.where(rng.random(Y.shape) < 0.3, np.nan, Y)
    params = {**OPTIONS.get(name, {}), "num_leaves": 9, "min_data_in_leaf": 0, "min_sum_hessian_in_leaf": 15.0}
    if weights is not None:
        params["target_weights"] = weights
    assert _check_masked_splits(device, X, Y, params) >= 3


SEARCHES = ["cat_random_search", "local_imputation", "random_local_imputation"]


def run_masked_search_case(device, seed, search):
    """cat_random_search or missing_value_policy with labels missing per target, some rows without any, and weights."""
    rng = np.random.default_rng([seed, 1350])
    cat = (1, 3) if search == "cat_random_search" else ()
    X, Y = make_data(seed + 2000, 900, 4, int(rng.integers(2, 7)), cat=cat, num_cats=11)
    Y = _mask_by_feature(rng, X, Y)
    Y[rng.random(len(Y)) < 0.05] = np.nan
    params = {
        "lambda_l1": float(rng.choice([0.0, 2.0])),
        "lambda_l2": float(rng.choice([0.0, 1.0, 10.0])),
        "num_leaves": int(rng.integers(3, 9)),
        "min_data_in_leaf": 0,
        "min_sum_hessian_in_leaf": 25.0123,  # no sum of Hessians equals it
    }
    if cat:
        params.update(cat_random_search=int(rng.choice([1, 7, 300])), max_cat_to_onehot=2)
        params.update(min_data_per_group=1, cat_smooth=0.5, cat_l2=float(rng.choice([0.0, 3.0])))
    else:
        params.update(missing_value_policy=search)
    if rng.random() < 0.5:
        params["target_weights"] = rng.choice([0.1, 1.0, 4.0], size=Y.shape[1]).tolist()
    return _check_masked_splits(device, X, Y, params, cat)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("search", SEARCHES)
def test_random_searches_with_missing_labels_split_as_the_reference(search, seed, device):
    run_masked_search_case(device, seed, search)


def run_masked_case(device, seed):
    rng = np.random.default_rng([seed, 1075])
    num_targets = int(rng.integers(2, 7))
    X, Y = make_data(seed + 1000, int(rng.choice([200, 700, 1500])), num_targets=num_targets, nan=bool(rng.integers(2)))
    Y = _mask_by_feature(rng, X, Y)
    params = {
        **OPTIONS.get(str(rng.choice(["plain", "l1", "max_delta"])), {}),
        "lambda_l2": float(rng.choice([0.0, 1.0, 10.0])),
        "num_leaves": int(rng.integers(2, 16)),
        "min_data_in_leaf": 0,
        "min_sum_hessian_in_leaf": float(rng.choice([1.0123, 8.0123])),  # no sum of Hessians equals it
    }
    if rng.random() < 0.5:
        weights = rng.choice([0.0, 0.1, 1.0, 4.0], size=num_targets)
        weights[0] = 1.0
        params["target_weights"] = weights.tolist()
        kept = int((weights > 0).sum())
        if 2 <= kept < num_targets and rng.random() < 0.7:  # the sketch then keeps exactly the targets with a weight
            params.update(sketch_method=str(rng.choice(["top_k", "random_sample"])), sketch_outputs=kept)
    _check_masked_splits(device, X, Y, params)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(16))
def test_random_masked_cases_split_as_the_reference(seed, device):
    run_masked_case(device, seed)


@pytest.mark.skipif(not IS_CUDA, reason="CUDA tests run only when TASK=cuda")
@pytest.mark.parametrize("name", list(OPTIONS))
@pytest.mark.parametrize("sketch", [{}, {"sketch_method": "top_k", "sketch_outputs": 2}], ids=["none", "top_k"])
def test_cpu_and_cuda_agree_with_missing_labels_and_weights(name, sketch):
    X, Y = make_data(47, n=1500, num_features=8, num_targets=4, cat=(2,), num_cats=9)
    Y[np.random.default_rng(47).random(Y.shape) < 0.25] = np.nan
    params = {**OPTIONS[name], **sketch, "num_leaves": 15, "min_data_per_group": 10, "boost_from_average": True}
    params["target_weights"] = [1.0, 0.2, 3.0, 0.7]
    cpu, cuda = (train(device, X, Y, params, rounds=5, cat=(2,)) for device in ("cpu", "cuda"))
    assert max(leaves_per_tree(cpu)) > 3
    assert_same_structure(cpu, cuda)
    np.testing.assert_allclose(cpu.predict(X), cuda.predict(X), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("num_cats", [3, 9], ids=["onehot", "sorted"])
@pytest.mark.parametrize("name", ["l1", "smooth", "max_delta", "extra", "all"])
def test_categorical_matches_brute_force_reference(name, num_cats, device):
    params = {**OPTIONS[name], "num_leaves": 9, "min_data_per_group": 10, "cat_l2": 3.0, "cat_smooth": 5.0}
    check_against_reference(device, 5, params, cat=(1, 3), num_cats=num_cats)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["l1", "smooth", "max_delta", "prune"])
def test_one_target_limit_matches_scalar_trees(name, device):
    """A second target that is always zero adds nothing to any gain, so the tree must be the scalar learner's."""
    option = dict(OPTIONS[name])
    # The scalar CPU learner no longer searches a feature below a node where it had no positive gain. Strong lambda_l1 or
    # max_delta_step make it lose splits that way which the reference, and so the vector learner, finds.
    if name == "l1":
        option["lambda_l1"] = 1.0
    if name == "max_delta":
        option["max_delta_step"] = 2.0
    X, Y = make_data(7, cat=(2,), num_cats=9)
    Y[:, 1:] = 0.0
    params = {**option, "num_leaves": 12, "min_data_per_group": 10}
    vector = train(device, X, Y[:, :2], params, rounds=5, cat=(2,))
    scalar = train(device, X, Y[:, 0], {**params, "objective": "regression", "tree_mode": "scalar"}, 5, (2,))
    assert_same_structure(vector, scalar)
    pred = vector.predict(X)
    np.testing.assert_allclose(pred[:, 0], scalar.predict(X), rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(pred[:, 1], 0.0)


@pytest.mark.skipif(not IS_CUDA, reason="CUDA tests run only when TASK=cuda")
@pytest.mark.parametrize("name", list(OPTIONS))
@pytest.mark.parametrize("extra", [{}, {"objective": "multiclass"}, {"sketch_method": "top_k", "sketch_outputs": 2}])
def test_cpu_and_cuda_grow_the_same_trees(name, extra):
    X, Y = make_data(11, n=1500, num_features=8, num_targets=4, cat=(2,), num_cats=9)
    label = to_classes(Y) if extra.get("objective") == "multiclass" else Y
    # multiclass gradients are bounded by one, so its options need smaller values to leave a tree standing
    scale = 0.1 if label.ndim == 1 else 1.0
    option = {k: v * scale if k in ("lambda_l1", "post_prune_gamma") else v for k, v in OPTIONS[name].items()}
    if "sketch_method" in extra and "max_delta_step" in option:
        # the two kept targets have large means: a small cap saturates both children of every split, which gains nothing
        option["max_delta_step"] = 5.0
    params = {**option, **extra, "num_leaves": 15, "min_data_per_group": 10, "num_class": 4}
    cpu = train("cpu", X, label, params, rounds=5, cat=(2,))
    cuda = train("cuda", X, label, params, rounds=5, cat=(2,))
    assert max(leaves_per_tree(cpu)) > 3
    assert_same_structure(cpu, cuda)
    np.testing.assert_allclose(cpu.predict(X), cuda.predict(X), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_options_turned_on_during_training(device):
    X, Y = make_data(41)
    params = {"num_leaves": 8, "learning_rate": 0.5}
    options = {k: v for k, v in OPTIONS["all"].items() if k != "lambda_l2"}
    bst = train(device, X, Y, params, rounds=1)
    first, _ = reference_train(X, Y, None, (), params, 1, bst)

    def reset(env):
        if env.iteration == 1:
            env.model.reset_parameter(options)

    reset.before_iteration = True
    bst = train(device, X, Y, params, rounds=2, callbacks=[reset])
    np.testing.assert_allclose(bst.predict(X, num_iteration=1), first, rtol=2e-5, atol=2e-5)
    expected, _ = reference_train(X, Y, None, (), {**params, **options}, 1, bst, start=first, first_tree=1)
    np.testing.assert_allclose(bst.predict(X), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("prune", [0.0, 15.0])
@pytest.mark.parametrize("max_delta_step", [0.0, 0.8, -1.0])
def test_refit_smooths_every_target_down_the_tree(max_delta_step, prune, device):
    """multiclass refits the leaves with each class's own hessian; path_smooth and pruning must apply to that refit."""
    X, Y = make_data(13, n=900, num_targets=3)
    label = to_classes(Y)
    params = {"path_smooth": 15.0, "lambda_l1": 0.5, "lambda_l2": 1.0, "post_prune_gamma": prune, "num_leaves": 10}
    params.update(objective="multiclass", num_class=3, learning_rate=1.0, max_delta_step=max_delta_step)
    bst = train(device, X, label, params, rounds=1)
    prob = np.full((len(X), 3), 1.0 / 3.0)
    grad = prob - np.eye(3)[label]
    hess = 1.5 * prob * (1.0 - prob)
    leaf = bst.predict(X, pred_leaf=True).reshape(-1)
    p = {**DEFAULTS, **params}
    if max_delta_step < 0:
        p["max_delta_step"] = 1.0  # the automatic cap, 1 / learning_rate
    expected = {}

    def rows_of(node):
        if "leaf_index" in node:
            return np.flatnonzero(leaf == node["leaf_index"])
        return np.concatenate([rows_of(node["left_child"]), rows_of(node["right_child"])])

    def walk(node, parent):
        rows = rows_of(node)
        q = p if parent is not None else {**p, "path_smooth": 0.0}
        out = _output(grad[rows].sum(0), hess[rows].sum(0), p["lambda_l2"], len(rows), parent, q)
        if "leaf_index" in node:
            expected[node["leaf_index"]] = out
        else:
            walk(node["left_child"], out)
            walk(node["right_child"], out)

    tree = bst.dump_model()["tree_info"][0]
    walk(tree["tree_structure"], None)
    assert len(expected) > 2
    np.testing.assert_allclose(
        bst.predict(X, raw_score=True), np.stack([expected[i] for i in leaf]), rtol=1e-5, atol=1e-6
    )
    if prune > 0:
        unpruned = train(device, X, label, {**params, "post_prune_gamma": 0.0}, rounds=1)
        assert leaves_per_tree(bst)[0] < leaves_per_tree(unpruned)[0]


@pytest.mark.parametrize("device", DEVICES)
def test_automatic_max_delta_step_stays_out_of_the_split_search(device):
    X, Y = make_data(7, n=900)
    label = to_classes(Y)
    params = {"objective": "multiclass", "num_leaves": 8, "learning_rate": 1.0}
    auto, off, explicit = (
        train(device, X, label, {**params, "num_class": 3, "max_delta_step": step}, rounds=1)
        for step in (-1.0, 0.0, 1.0)
    )
    assert_same_structure(auto, off)
    assert np.abs(off.predict(X, raw_score=True)).max() > 1.0 + 1e-3
    assert np.abs(auto.predict(X, raw_score=True)).max() <= 1.0 + 1e-9
    assert np.abs(explicit.predict(X, raw_score=True)).max() <= 1.0 + 1e-9
    auto_root = auto.dump_model()["tree_info"][0]["tree_structure"]
    off_root = off.dump_model()["tree_info"][0]["tree_structure"]
    exp_root = explicit.dump_model()["tree_info"][0]["tree_structure"]
    assert split_gains(auto_root) == pytest.approx(split_gains(off_root), rel=1e-10)
    assert sum(split_gains(exp_root)) < sum(split_gains(auto_root))

    def left_mask(node):
        col = X[:, node["split_feature"]]
        return np.where(np.isnan(col), node["default_left"], col <= node["threshold"])

    prob = np.full((len(X), 3), 1.0 / 3.0)
    grad = prob - np.eye(3)[label]
    shared_hess = 1.5 * prob[0, 0] * (1.0 - prob[0, 0])
    total_g = grad.sum(axis=0)
    total_h = len(X) * shared_hess

    def best_root(cap):
        p = {**DEFAULTS, **params, "max_delta_step": cap}
        parent = _gain(total_g, total_h, 0.0, len(X), 0.0, p)
        best = (-np.inf, None)
        for f in range(X.shape[1]):
            col = X[:, f]
            missing = np.isnan(col)
            vals = np.unique(col[~missing])
            for thr in vals[:-1]:
                for missing_left in (True, False):
                    mask = np.where(missing, missing_left, col <= thr)
                    nl = int(mask.sum())
                    if min(nl, len(X) - nl) < p["min_data_in_leaf"]:
                        continue
                    gl = grad[mask].sum(axis=0)
                    hl = nl * shared_hess
                    gain = _gain(gl, hl, 0.0, nl, 0.0, p) + _gain(total_g - gl, total_h - hl, 0.0, len(X) - nl, 0.0, p)
                    gain -= parent
                    if gain > best[0]:
                        best = (gain, (f, missing_left, mask))
        return best

    unlim_gain, (unlim_f, unlim_missing, unlim_mask) = best_root(0.0)
    lim_gain, (lim_f, lim_missing, lim_mask) = best_root(1.0)
    assert not np.array_equal(unlim_mask, lim_mask)
    for node in (auto_root, off_root):
        assert (node["split_feature"], node["default_left"]) == (unlim_f, unlim_missing)
        np.testing.assert_array_equal(left_mask(node), unlim_mask)
        assert node["split_gain"] == pytest.approx(unlim_gain, rel=1e-6)
    assert (exp_root["split_feature"], exp_root["default_left"]) == (lim_f, lim_missing)
    np.testing.assert_array_equal(left_mask(exp_root), lim_mask)
    assert exp_root["split_gain"] == pytest.approx(lim_gain, rel=1e-6)
    assert not np.array_equal(left_mask(auto_root), left_mask(exp_root))


@pytest.mark.parametrize("device", DEVICES)
def test_pruning_the_whole_tree_leaves_the_averages(device):
    X, Y = make_data(17)
    bst = train(device, X, Y, {"post_prune_gamma": 1e9, "num_leaves": 8})
    assert bst.num_trees() == 1
    np.testing.assert_allclose(bst.predict(X), np.tile(Y.mean(0), (len(X), 1)), rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_small_max_delta_step_learns_targets_far_from_zero(device):
    """The cap saturates every split of the first tree, which gains nothing: training goes on from the averages."""
    x = np.repeat([0.0, 1.0], 50)
    Y = np.stack([x + 2.0, x + 3.0], axis=1)
    bst = train(device, x[:, None], Y, {"max_delta_step": 0.5, "learning_rate": 1.0, "num_leaves": 4}, rounds=10)
    np.testing.assert_allclose(bst.predict(x[:, None]), Y, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("split", [(20, 40), (21, 179), (22, 178)])
@pytest.mark.parametrize("path_smooth", [0.0, 1.0])
def test_saturated_outputs_do_not_split_on_rounding(device, split, path_smooth):
    x = np.repeat([0.0, 1.0], split)
    Y = np.stack([x + 2.0, x + 3.0], axis=1)
    params = {"max_delta_step": 0.3, "path_smooth": path_smooth, "num_leaves": 4, "min_data_in_leaf": 5}
    bst = train(device, x[:, None], Y, params, rounds=1)
    assert leaves_per_tree(bst) == [1]
    np.testing.assert_allclose(bst.predict(x[:, None]), np.tile(Y.mean(0), (len(x), 1)), rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_unreached_max_delta_step_changes_no_gain(device):
    """A target with a large mean must not hide the other target's gain, which pruning compares with its threshold."""
    x = np.repeat([0.0, 1.0], 100)
    Y = np.stack([np.full(200, 50000.0), 2 * x - 1], axis=1)
    params = {"num_leaves": 2, "learning_rate": 1.0, "post_prune_gamma": 175.0}
    for cap in (0.0, 100000.0):
        bst = train(device, x[:, None], Y, {**params, "max_delta_step": cap}, rounds=1)
        tree = bst.dump_model()["tree_info"][0]
        assert tree["num_leaves"] == 2
        np.testing.assert_allclose(tree["tree_structure"]["split_gain"], 200.0, rtol=1e-3)


@pytest.mark.skipif(not IS_CUDA, reason="CUDA tests run only when TASK=cuda")
def test_missing_against_one_value_counts_alike():
    """One finite bin and the missing one, with weights: both devices estimate the counts from the missing side."""
    x = np.repeat([1.0, np.nan], [20, 80])
    weight = np.repeat([19.5 / 20, 80.5 / 80], [20, 80])
    y = np.repeat([3.0, 0.0], [20, 80])
    params = {"lambda_l1": 0.1, "min_data_in_leaf": 20, "num_leaves": 2}
    cpu, cuda = (train(d, x[:, None], np.stack([y, -y], 1), params, rounds=1, weight=weight) for d in ("cpu", "cuda"))
    assert_same_structure(cpu, cuda)
    np.testing.assert_allclose(cpu.predict(x[:, None]), cuda.predict(x[:, None]), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(OPTIONS))
def test_quantized_training_honours_the_options(name, device):
    X, Y = make_data(19, n=1500)
    base = {"num_leaves": 12, "quant_mode": "fixedpoint"}
    params = {**base, **OPTIONS[name]}
    if name == "prune":
        params["post_prune_gamma"] = 80.0  # more rows than the other tests, so larger gains
    plain = train(device, X, Y, base, rounds=4)
    bst = train(device, X, Y, params, rounds=4)
    assert bst.model_to_string().split("\nparameters:")[0] != plain.model_to_string().split("\nparameters:")[0]
    pred = bst.predict(X)
    exact = train(device, X, Y, {**params, "quant_mode": "none"}, rounds=4).predict(X)
    # the quantized search may pick other splits; it must stay close to the exact one, much closer than no model at all
    assert np.mean((pred - exact) ** 2) < 0.1 * np.mean(exact**2)


@pytest.mark.parametrize("device", DEVICES)
def test_options_survive_a_text_roundtrip(device):
    X, Y = make_data(23)
    bst = train(device, X, Y, {**OPTIONS["all"], "num_leaves": 8})
    again = flc.Booster(model_str=bst.model_to_string())
    np.testing.assert_array_equal(bst.predict(X), again.predict(X))


@pytest.mark.parametrize("device", DEVICES)
def test_feature_fraction_bylevel_is_refused_not_ignored(device):
    X, Y = make_data(29)
    with pytest.raises(flc.basic.FalcataError, match="feature_fraction_bylevel"):
        train(device, X, Y, {"feature_fraction_bylevel": 0.5})
    booster = _live_booster(device, X, Y)
    with pytest.raises(flc.basic.FalcataError, match="feature_fraction_bylevel"):
        booster.reset_parameter({"feature_fraction_bylevel": 0.5})


def test_feature_group_weights_change_vector_leaf_trees():
    X, Y = make_data(31)
    groups = {"feature_groups": [0, 0, 0, 1, 1]}
    plain = train("cpu", X, Y, groups)
    weighted = train("cpu", X, Y, {**groups, "feature_group_weights": [1e-6, 1.0]})

    def first_feature(booster):
        return booster.dump_model()["tree_info"][0]["tree_structure"]["split_feature"]

    assert first_feature(plain) < 3 <= first_feature(weighted)


def _random_case(seed):
    rng = np.random.default_rng(10_000 + seed)

    def pick(*values):
        return values[rng.integers(len(values))]

    params = {
        "lambda_l1": pick(0.0, 0.5, 5.0, 30.0),
        "lambda_l2": pick(0.0, 1.0, 20.0),
        "max_delta_step": pick(0.0, 0.0, 0.2, 1.0),
        "path_smooth": pick(0.0, 1.0, 10.0, 100.0),
        "extra_trees": bool(rng.integers(2)),
        "extra_seed": int(rng.integers(1000)),
        "feature_fraction_bynode": pick(1.0, 1.0, 0.7, 0.4),
        "feature_fraction_seed": int(rng.integers(1000)),
        "post_prune_gamma": pick(0.0, 0.0, 3.0, 20.0),
        "min_gain_to_split": pick(0.0, 0.0, 2.0),
        "min_data_in_leaf": int(pick(10, 20, 40)),
        "num_leaves": int(pick(4, 8, 16)),
        "max_depth": int(pick(-1, -1, 3, 5)),
        "learning_rate": pick(0.1, 0.5),
        "min_data_per_group": int(pick(1, 10, 50)),
        "cat_l2": pick(0.0, 10.0),
        "cat_smooth": pick(1.0, 10.0),
    }
    num_features = int(rng.integers(2, 9))
    cat = tuple(f for f in range(num_features) if rng.random() < 0.25)
    data = {
        "n": int(rng.integers(120, 900)),
        "num_features": num_features,
        "num_targets": int(pick(2, 3, 5, 8)),
        "nan": bool(rng.integers(2)),
        "num_cats": int(pick(2, 3, 6, 12)),
    }
    if params["max_delta_step"] > 0:
        params["min_gain_to_split"] = max(params["min_gain_to_split"], 1e-3)
    return params, {"cat": cat, "weighted": bool(rng.integers(2)), "rounds": int(rng.integers(1, 5)), **data}


def run_random_case(device, seed):
    params, data = _random_case(seed)
    check_against_reference(device, seed, params, **data)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(12))
def test_random_cases_match_brute_force_reference(seed, device):
    run_random_case(device, seed)


@pytest.mark.skipif(not IS_CUDA, reason="CUDA tests run only when TASK=cuda")
def test_zero_as_missing_with_a_frequent_negative_bin():
    """Bin 0 is not stored here, holds most rows and is not the missing bin: the forward scan has to restore it."""
    rng = np.random.default_rng(43)
    x = np.repeat([-2.0, -1.0, 0.0, 1.0], [800, 100, 100, 100])
    X = np.stack([x, rng.normal(size=len(x))], axis=1)
    # the zeros behave as the ones do, so the best split sends the missing values right
    Y = np.stack([(x >= 0) * 2.0, (x >= 0) * -1.0], axis=1) + rng.normal(scale=0.1, size=(len(x), 2))
    params = {"zero_as_missing": True, "num_leaves": 4, "lambda_l1": 0.5}
    cpu, cuda = (train(device, X, Y, params) for device in ("cpu", "cuda"))
    assert_same_structure(cpu, cuda)
    np.testing.assert_allclose(cpu.predict(X), cuda.predict(X), rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not IS_CUDA, reason="CUDA tests run only when TASK=cuda")
@pytest.mark.parametrize("extra_trees", [False, True])
def test_categorical_ties_and_empty_categories(extra_trees):
    """Tied sort keys with different targets keep the bin order, and cat_smooth=0 leaves absent categories out."""
    rng = np.random.default_rng(47)
    cats = np.repeat(np.arange(6), 100)
    side = (cats >= 2).astype(np.float64) * 2 - 1
    X = np.stack([cats, rng.integers(0, 2, len(cats))], axis=1).astype(np.float64)
    Y = np.stack([side, -side], axis=1)
    params = {
        "lambda_l1": 0.5,
        "cat_smooth": 0.0,
        "cat_l2": 0.0,
        "min_data_per_group": 1,
        "extra_trees": extra_trees,
        "num_leaves": 6,
        "learning_rate": 0.5,
    }
    cpu, cuda = (train(device, X, Y, params, rounds=6, cat=(0,)) for device in ("cpu", "cuda"))
    assert_same_structure(cpu, cuda)
    np.testing.assert_allclose(cpu.predict(X), cuda.predict(X), rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not IS_CUDA, reason="CUDA tests run only when TASK=cuda")
def test_categorical_gain_ties_between_directions():
    """Complementary category sets from the two scan directions tie; both devices keep the first direction's."""
    cats = np.repeat(np.arange(5), 60)
    side = np.where(cats < 3, -1.0, 1.5)
    X = cats[:, None].astype(np.float64)
    params = {"path_smooth": 1.0, "cat_smooth": 0.0, "cat_l2": 0.0, "min_data_per_group": 1, "num_leaves": 2}
    cpu, cuda = (train(d, X, np.stack([side, side], axis=1), params, rounds=1, cat=(0,)) for d in ("cpu", "cuda"))
    assert_same_structure(cpu, cuda)
    unseen = np.array([[0.0], [4.0], [17.0]])
    np.testing.assert_allclose(cpu.predict(unseen), cuda.predict(unseen), rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not IS_CUDA, reason="CUDA tests run only when TASK=cuda")
def test_restored_bin_count_rounds_like_cpu():
    """With weights, counts are rounded Hessian shares: bin 0's comes from its own share, not from what is left over."""
    x = np.repeat([0.0, 1.0, np.nan], [20, 40, 40])
    weight = np.repeat([19.6 / 20, 39.7 / 40, 40.7 / 40], [20, 40, 40])
    y = np.repeat([3.0, 0.0, 0.0], [20, 40, 40])
    X, Y = x[:, None], np.stack([y, -y], axis=1)
    params = {"lambda_l1": 0.1, "min_data_in_leaf": 20, "num_leaves": 2}
    cpu, cuda = (train(d, X, Y, params, rounds=1, weight=weight) for d in ("cpu", "cuda"))
    assert cpu.dump_model()["tree_info"][0]["num_leaves"] == 2
    assert_same_structure(cpu, cuda)


@pytest.mark.skipif(not IS_CUDA, reason="CUDA tests run only when TASK=cuda")
@pytest.mark.parametrize("seed", range(3))
def test_feature_sampling_by_node_after_categorical_ties(seed):
    """With three categories, complementary sets tie; which child is left decides the later nodes' feature draws."""
    X, Y = make_data(60 + seed, n=1500, num_features=8, cat=(0, 1), num_cats=3)
    params = {"feature_fraction_bynode": 0.6, "num_leaves": 8, "cat_smooth": 1.0}
    cpu, cuda = (train(device, X, Y, params, rounds=5, cat=(0, 1)) for device in ("cpu", "cuda"))
    assert_same_structure(cpu, cuda)
    np.testing.assert_allclose(cpu.predict(X), cuda.predict(X), rtol=1e-5, atol=1e-6)


# ---- sketching: L1 and the cap are in the units of a real target, a projected plane is not ---------------------------


def _many_targets(num_targets=24):
    """A shared step in one feature, plus noise on every target."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(1200, 5))
    return X, 2.0 * (X[:, :1] > 0) + rng.normal(size=(1200, num_targets))


def _live_booster(device, X, Y, **params):
    """train() returns a booster reloaded from text, without the training configuration a reset starts from."""
    params = {"objective": "multi_regression", "tree_mode": "vector_leaf", "num_class": Y.shape[1], **params}
    params = {"num_leaves": 8, "device_type": device, "quant_mode": "none", "verbosity": -1, **params}
    return flc.Booster(params, flc.Dataset(X, Y))


def _model_trees(booster):
    return booster.model_to_string().split("\nparameters:")[0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("option", [{"lambda_l1": 60.0}, {"max_delta_step": 0.5}], ids=["l1", "cap"])
@pytest.mark.parametrize("size", [{}, {"num_class": 8, "sketch_outputs": 4}], ids=["24-targets", "4-of-8-planes"])
def test_default_sketch_keeps_whole_targets_with_a_limit_per_target(size, option, device):
    X, Y = _many_targets(size.get("num_class", 24))
    params = {**size, **option, "num_leaves": 8}
    default = train(device, X, Y, params)
    assert _model_trees(default) == _model_trees(train(device, X, Y, {**params, "sketch_method": "top_k"}))
    assert max(leaves_per_tree(default)) > 1
    assert np.abs(default.predict(X)).max() > 0


@pytest.mark.parametrize("device", DEVICES)
def test_default_sketch_with_l1_does_not_split_on_mixed_noise(device):
    """A projected plane's sums are about sqrt(T / K) larger: L1 let it split where every target's output was zero."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(2000, 6))
    Y = rng.normal(size=(2000, 64)) + 2.0 * rng.normal(size=(2000, 1))
    assert np.abs(Y.sum(axis=0)).max() < 400
    booster = train(device, X, Y, {"lambda_l1": 400.0, "num_leaves": 16})
    assert leaves_per_tree(booster)[0] == 1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("option", [{}, {"path_smooth": 5.0}, {"max_delta_step": -1.0}])
def test_default_sketch_is_still_a_projection_without_such_a_limit(option, device):
    X, Y = _many_targets()
    params = {**option, "num_leaves": 8}
    default = train(device, X, Y, params)
    assert _model_trees(default) == _model_trees(train(device, X, Y, {**params, "sketch_method": "random_proj"}))
    assert _model_trees(default) != _model_trees(train(device, X, Y, {**params, "sketch_method": "top_k"}))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("option", [{"lambda_l1": 1.0}, {"max_delta_step": 0.5}], ids=["l1", "cap"])
def test_projection_with_a_limit_per_target_is_refused(option, device):
    X, Y = _many_targets()
    with pytest.raises(flc.basic.FalcataError, match="random_proj.*top_k.*none"):
        train(device, X, Y, {**option, "sketch_method": "random_proj"})
    booster = _live_booster(device, X, Y, sketch_method="random_proj")
    booster.update()
    with pytest.raises(flc.basic.FalcataError, match="random_proj.*top_k.*none"):
        booster.reset_parameter(option)
    booster.update()
    assert booster.num_trees() == 2


@pytest.mark.parametrize("device", DEVICES)
def test_resetting_l1_moves_the_default_sketch_to_whole_targets(device):
    X, Y = _many_targets()
    booster = _live_booster(device, X, Y)
    booster.update()
    if device == "cuda":  # its buffers are laid out for one sketch method
        with pytest.raises(flc.basic.FalcataError, match="random_proj -> top_k.*set sketch_method=top_k"):
            booster.reset_parameter({"lambda_l1": 60.0})
    else:
        booster.reset_parameter({"lambda_l1": 60.0})
    booster.update()
    assert booster.num_trees() == 2


def test_the_choice_of_top_k_is_logged_once(capfd):
    X, Y = _many_targets()
    train(
        "cpu", X, Y, {"lambda_l1": 60.0, "verbosity": 1}, callbacks=[flc.reset_parameter(learning_rate=[0.3, 0.2, 0.1])]
    )
    out, err = capfd.readouterr()
    assert (out + err).count("sketch_method=auto uses top_k") == 1
    train("cpu", X, Y, {"verbosity": 1})
    out, err = capfd.readouterr()
    assert "uses top_k" not in out + err


@pytest.mark.skipif(not IS_CUDA, reason="CUDA tests run only when TASK=cuda")
@pytest.mark.parametrize("path_smooth", [0.0, 5.0])
@pytest.mark.parametrize("objective", ["multi_quantile", "multi_label", "distributional"])
def test_pruning_matches_the_cpu_for_every_kind_of_objective(objective, path_smooth):
    X, Y = make_data(17, n=1500, num_features=6, num_targets=3)
    label, num_class = {
        "multi_quantile": (Y[:, 0], 3),
        "multi_label": ((Y > Y.mean(axis=0)).astype(np.float64), 3),
        "distributional": (Y[:, 0], 2),
    }[objective]
    params = {"objective": objective, "num_class": num_class, "num_leaves": 15, "path_smooth": path_smooth}
    if objective == "multi_quantile":
        params["quantile_alphas"] = [0.2, 0.5, 0.8]
    unpruned = train("cpu", X, label, params, rounds=1)
    gains = sorted(
        float(g)
        for line in unpruned.model_to_string().splitlines()
        if line.startswith("split_gain=")
        for g in line.split("=")[1].split()
    )
    params["post_prune_gamma"] = gains[len(gains) // 2] * 1.001
    cpu, cuda = (train(device, X, label, params, rounds=4) for device in ("cpu", "cuda"))
    assert 1 < leaves_per_tree(cpu)[0] < leaves_per_tree(unpruned)[0]
    assert_same_structure(cpu, cuda)
    np.testing.assert_allclose(cuda.predict(X), cpu.predict(X), rtol=1e-5, atol=1e-6)
