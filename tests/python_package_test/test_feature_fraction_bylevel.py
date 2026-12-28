"""feature_fraction_bylevel (alias colsample_bylevel): one feature sample per tree depth.

The reference is an independent Python port of the sampler's definition: which features a node may split on follows
from the seed, the tree's index, the depth and the node's path from the root. Every split of a trained model is held
against it, so a training route that ignored the option, or counted depths or trees in another way, fails here. The
samples nest as in XGBoost: tree sample > level sample > node sample.
"""

import json
import multiprocessing as mp
import os
import re
import socket

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _has_metal_predictor

CUDA = os.environ.get("TASK", "") == "cuda"
METAL = _has_metal_predictor()
needs_cuda = pytest.mark.skipif(not CUDA, reason="requires CUDA-enabled Falcata build (set TASK=cuda)")
needs_metal = pytest.mark.skipif(not METAL, reason="requires Apple Silicon Metal-enabled Falcata build")
DEVICES = ["cpu", pytest.param("cuda", marks=needs_cuda), pytest.param("metal", marks=needs_metal)]
NUM_FEATURES = 40
M64 = (1 << 64) - 1


# ---- the reference sampler ----
def _mix(z):
    z = (z + 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


class _Random:
    def __init__(self, seed):
        self.x = seed & 0xFFFFFFFF

    def _next(self):
        self.x = (214013 * self.x + 2531011) & 0xFFFFFFFF
        return self.x

    def sample(self, n, k):
        if k > n or k <= 0:
            return []
        if k == n:
            return list(range(n))
        if k > 1 and k > n / np.log2(k):
            out = []
            for i in range(n):
                if ((self._next() >> 16) & 0x7FFF) / 32768.0 < (k - len(out)) / (n - i):
                    out.append(i)
            return out
        chosen = set()
        for r in range(n - k, n):
            v = (self._next() & 0x7FFFFFFF) % (r + 1)
            chosen.add(r if v in chosen else v)
        return sorted(chosen)


def _count(n, fraction):
    return max(int(n * fraction + 0.5), min(1, n))


class Reference:
    """The samples of a run: feature_fraction_seed, the three fractions and the number of features."""

    def __init__(self, seed, num_features, bytree=1.0, bylevel=1.0, bynode=1.0, num_trees=100):
        self.seed, self.bylevel, self.bynode = seed, bylevel, bynode
        stream = _Random(seed)
        count = _count(num_features, bytree)
        if bytree >= 1.0:
            self.trees = [list(range(num_features))] * num_trees
        else:
            stream.sample(num_features, count)  # drawn when the learner takes its data
            self.trees = [stream.sample(num_features, count) for _ in range(num_trees)]

    def _draw(self, key, pool, fraction):
        rng = _Random(_mix(_mix(self.seed) ^ key) >> 32)
        return [pool[i] for i in rng.sample(len(pool), _count(len(pool), fraction))]

    def level(self, tree, depth):
        return self._draw(
            _mix(_mix(tree ^ 0xA54FF53A5F1D36F1) ^ depth),
            self.trees[tree],
            self.bylevel,
        )

    def node(self, tree, path):
        key = _mix(tree ^ 0x3C6EF372FE94F82B)
        for side in path:
            key = _mix(key ^ (0x6A09E667F3BCC908 if side == "L" else 0xBB67AE8584CAA73B))
        return self._draw(key, self.level(tree, len(path)), self.bynode)


def _splits(tree):
    """(path from the root, features the node splits on) of every internal node of a dumped tree."""
    stack = [("", tree["tree_structure"])]
    while stack:
        path, node = stack.pop()
        if "split_feature" not in node:
            continue
        features = node.get("oblique_features") or [node["split_feature"]]
        yield (
            path,
            [int(f) for f in (features if isinstance(features, list) else [features])],
        )
        stack += [(path + "L", node["left_child"]), (path + "R", node["right_child"])]


def _check_model(booster, reference, oblivious=False, tree_index=lambda i: i):
    count = 0
    for i, tree in enumerate(booster.dump_model()["tree_info"]):
        t = tree_index(i)
        for path, features in _splits(tree):
            allowed = set(reference.node(t, "L" * len(path) if oblivious else path))
            assert allowed <= set(reference.level(t, len(path))) <= set(reference.trees[t])
            assert set(features) <= allowed, f"tree {t}, node '{path}': {features} not in {sorted(allowed)}"
            count += 1
    return count


def _data(rows=3000, num_features=NUM_FEATURES, seed=5):
    # every feature carries the same weight, so what a node splits on depends on what it may search
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((rows, num_features))
    y = X.sum(axis=1) + 0.3 * rng.standard_normal(rows)
    return X, y


def _strip(booster):
    return booster.model_to_string().split("\nparameters:")[0]


BASE = {
    "objective": "regression",
    "min_data_in_leaf": 5,
    "verbose": -1,
    "feature_fraction_seed": 11,
    "num_threads": 4,
}
LEVELS = {"num_leaves": 31, "max_depth": 5}
FRACTIONS = [(1.0, 0.3, 1.0), (0.6, 0.5, 0.5), (1.0, 0.25, 0.1)]
# name: (devices, params, oblivious)
ROUTES = {
    "leafwise": ("cpu cuda metal", {"num_leaves": 31}, False),
    "depth_limited": ("cpu cuda metal", LEVELS, False),
    "quantized": ("cpu cuda metal", {"num_leaves": 31, "use_quantized_grad": True}, False),
    "quantized_depth_limited": (
        "cpu cuda metal",
        {**LEVELS, "use_quantized_grad": True},
        False,
    ),
    "fixedpoint": ("cuda metal", {**LEVELS, "quant_mode": "fixedpoint"}, False),
    "deep": ("cuda", {"num_leaves": 511, "max_depth": 9, "min_data_in_leaf": 1}, False),
    "row_wise": ("cpu", {"num_leaves": 31, "force_row_wise": True}, False),
    "col_wise": ("cpu", {"num_leaves": 31, "force_col_wise": True}, False),
    "small_pool": ("cpu", {"num_leaves": 31, "histogram_pool_size": 0.05}, False),
    "host_masks": (
        "cuda",
        {**LEVELS, "cuda_plan": "auto,device_bynode_masks:off"},
        False,
    ),
    "unkeyed_plan": (
        "cuda",
        {**LEVELS, "cuda_plan": "auto,level_bynode_masks:off"},
        False,
    ),
    "no_device_tree": ("cuda", {**LEVELS, "cuda_plan": "auto,device_tree:off"}, False),
    "no_hybrid": ("cuda", {"num_leaves": 31, "cuda_plan": "auto,hybrid:off"}, False),
    "oblivious": ("cpu cuda metal", {"tree_growth": "oblivious", "max_depth": 5}, True),
    "oblivious_quantized": (
        "cpu cuda metal",
        {"tree_growth": "oblivious", "max_depth": 5, "use_quantized_grad": True},
        True,
    ),
    "sparse_oblique": (
        "cpu cuda metal",
        {"split_axis": "sparse_oblique", "num_leaves": 15},
        False,
    ),
    "linear": ("cpu cuda metal", {"linear_tree": True, "num_leaves": 15}, False),
    "piecewise_linear": (
        "cpu cuda metal",
        {"linear_tree": True, "linear_split_gain": True, "num_leaves": 15},
        False,
    ),
    "monotone": (
        "cpu cuda metal",
        {"num_leaves": 31, "monotone_constraints": [1] * NUM_FEATURES},
        False,
    ),
    "extra_trees": ("cpu cuda metal", {"num_leaves": 31, "extra_trees": True}, False),
    "cegb": ("cpu cuda metal", {"num_leaves": 31, "cegb_penalty_split": 1e-6}, False),
    "honest": ("cpu cuda metal", {"num_leaves": 15, "honest": True}, False),
    "goss": ("cpu cuda metal", {"num_leaves": 31, "data_sample_strategy": "goss"}, False),
    "bagging": (
        "cpu cuda metal",
        {"num_leaves": 31, "bagging_fraction": 0.3, "bagging_freq": 1},
        False,
    ),
    "dart": ("cpu cuda metal", {"num_leaves": 31, "boosting": "dart"}, False),
    "rf": (
        "cpu cuda metal",
        {**LEVELS, "boosting": "rf", "bagging_fraction": 0.6, "bagging_freq": 1},
        False,
    ),
}


@pytest.mark.parametrize("fractions", FRACTIONS, ids=lambda f: "-".join(map(str, f)))
@pytest.mark.parametrize(
    ("device", "route"),
    [
        pytest.param(
            d,
            name,
            marks=[needs_cuda] if d == "cuda" else ([needs_metal] if d == "metal" else []),
        )
        for name, (devices, _, _) in ROUTES.items()
        for d in devices.split()
    ],
)
def test_every_route_searches_only_the_nodes_sample(device, route, fractions):
    bytree, bylevel, bynode = fractions
    _, extra, oblivious = ROUTES[route]
    X, y = _data()
    params = {
        **BASE,
        **extra,
        "device_type": device,
        "feature_fraction": bytree,
        "colsample_bylevel": bylevel,
        "feature_fraction_bynode": bynode,
    }
    booster = flc.train(params, flc.Dataset(X, y, params=params), 6)
    reference = Reference(11, NUM_FEATURES, bytree, bylevel, bynode)
    assert _check_model(booster, reference, oblivious) >= 12


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("shape", [{"num_leaves": 31}, LEVELS, {"num_leaves": 63, "max_depth": 8}])
def test_all_devices_draw_the_same_features(device, quantized, shape):
    # one feature per node: the split names the draw, so matching the reference on both devices is equality of the draws
    X, y = _data(seed=9)
    params = {
        **BASE,
        **shape,
        "device_type": device,
        "use_quantized_grad": quantized,
        "feature_fraction_bylevel": 0.2,
        "feature_fraction_bynode": 0.1,
    }
    booster = flc.train(params, flc.Dataset(X, y, params=params), 8)
    reference = Reference(11, NUM_FEATURES, 1.0, 0.2, 0.1)
    assert len(reference.node(0, "")) == 1
    assert _check_model(booster, reference) > 100


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("quantized", [False, True])
def test_multiclass_counts_every_class_tree(device, quantized):
    X, y = _data()
    label = np.digitize(y, np.quantile(y, [0.33, 0.66]))
    params = {
        **BASE,
        **LEVELS,
        "objective": "multiclass",
        "num_class": 3,
        "device_type": device,
        "use_quantized_grad": quantized,
        "feature_fraction": 0.7,
        "feature_fraction_bylevel": 0.3,
        "feature_fraction_bynode": 0.3,
    }
    booster = flc.train(params, flc.Dataset(X, label, params=params), 5)
    assert _check_model(booster, Reference(11, NUM_FEATURES, 0.7, 0.3, 0.3)) > 100


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("growth", [LEVELS, {"num_leaves": 31}, {"tree_growth": "oblivious", "max_depth": 5}])
def test_batched_ensemble_members_draw_as_their_own_boosters(device, growth):
    X, y = _data()
    params = {
        **BASE,
        **growth,
        "device_type": device,
        "feature_fraction": 0.7,
        "feature_fraction_bylevel": 0.3,
        "feature_fraction_bynode": 0.3,
    }
    seeds = [3, 11, 12345]
    ensemble = flc.Ensemble(
        params=params,
        members=[{"feature_fraction_seed": s} for s in seeds],
        num_boost_round=5,
    ).fit(flc.Dataset(X, y, params=params))
    for seed, booster in zip(seeds, ensemble.boosters_, strict=True):
        reference = Reference(seed, NUM_FEATURES, 0.7, 0.3, 0.3)
        assert _check_model(booster, reference, "tree_growth" in growth) >= 20


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batched", ["on", "off"])
def test_empty_bags_use_up_no_samples(device, batched):
    """A random forest round whose bag is empty grows no tree, so the next tree takes the samples it would have had."""
    rng = np.random.default_rng(2)
    X = rng.standard_normal((8, NUM_FEATURES))
    y = X @ rng.standard_normal(NUM_FEATURES)
    params = {
        "objective": "regression",
        "boosting": "rf",
        "device_type": device,
        "bagging_fraction": 0.3,
        "bagging_freq": 1,
        "min_data_in_leaf": 1,
        "min_data_in_bin": 1,
        "min_sum_hessian_in_leaf": 0,
        "max_depth": 3,
        "num_leaves": 8,
        "feature_fraction": 0.5,
        "feature_fraction_bylevel": 0.3,
        "feature_fraction_seed": 11,
        "verbose": -1,
    }
    if device == "cuda":
        params["cuda_plan"] = f"auto,forest_batched:{batched}"
    booster = flc.train(params, flc.Dataset(X, y, params=params), 60)
    trees = booster.dump_model()["tree_info"]
    reference = Reference(11, NUM_FEATURES, 0.5, 0.3)
    # a tree without splits had an empty bag, which uses up no index, or a bag of one row, which does: follow every
    # index the next tree can have
    possible = {0}
    for tree in trees:
        splits = list(_splits(tree))
        if not splits:
            possible |= {t + 1 for t in possible}
            continue
        possible = {t + 1 for t in possible if all(set(f) <= set(reference.node(t, path)) for path, f in splits)}
        assert possible, f"tree {tree['tree_index']} fits no sample"
    # some bag was empty: counting every round would have ended at 60
    assert max(possible) < len(trees)


def _update(booster, grown, kept):
    """One update. grown counts the trees grown so far; kept holds the kept iterations' tree indices, None = stopped."""
    active = booster.oob_stop_iterations() == 0
    iterations = booster.current_iteration()
    booster.update()
    if booster.current_iteration() > iterations:
        kept.append([grown + int(active[:c].sum()) if active[c] else None for c in range(len(active))])
    return grown + int(active.sum())


def check_stopped_outputs(params, X, y, updates=30):
    """Outputs that stop early (oob_early_stopping_window) grow no trees and use up no samples."""
    classes = params["num_class"]
    reference = Reference(
        params["feature_fraction_seed"],
        X.shape[1],
        params.get("feature_fraction", 1.0),
        params["feature_fraction_bylevel"],
        params.get("feature_fraction_bynode", 1.0),
        num_trees=400,
    )
    data = flc.Dataset(X, y, params=params, free_raw_data=False)
    booster = flc.Booster(params, data)
    grown, kept = 0, []
    for _ in range(updates):
        grown = _update(booster, grown, kept)
    # a tree that was rolled back has used up its sample
    booster.rollback_one_iter()
    kept.pop()
    for _ in range(3):
        grown = _update(booster, grown, kept)
    trees = booster.dump_model()["tree_info"]
    assert len(trees) == len(kept) * classes
    assert all(trees[i]["num_leaves"] == 1 for i in range(len(trees)) if kept[i // classes][i % classes] is None)
    _check_model(booster, reference, tree_index=lambda i: kept[i // classes][i % classes])

    # training that continues from a model starts counting anew, also where outputs stop again
    more = flc.train(params, data, 15, init_model=flc.Booster(model_str=booster.model_to_string()))
    first = len(kept)
    stops = [stop or 10**6 for stop in more.oob_stop_iterations()]
    grown = 0
    for iteration in range(first, more.num_trees() // classes):
        kept.append([None] * classes)
        for c in range(classes):
            if iteration < stops[c]:
                kept[-1][c] = grown
                grown += 1
    _check_model(more, reference, tree_index=lambda i: kept[i // classes][i % classes])
    return kept


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["multi_regression", "multi_label"])
@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"trees_per_gradient": 4},  # CUDA grows rounds ahead, and drops them when an output stops
        {"trees_per_gradient": 4, "feature_fraction": 0.7, "feature_fraction_bynode": 0.5},
        {"use_quantized_grad": True, "max_depth": 4},
    ],
    ids=["plain", "grown_ahead", "grown_ahead_all_fractions", "quantized"],
)
def test_outputs_that_stop_early_use_up_no_samples(device, objective, extra):
    rng = np.random.default_rng(3)
    X = rng.standard_normal((800, NUM_FEATURES))
    # the first output is noise and stops at once, the last one trains to the end
    y = X.sum(axis=1)[:, None] * np.array([0.0, 0.1, 1.0]) + rng.standard_normal((800, 3))
    params = {
        **BASE,
        "objective": objective,
        "num_class": 3,
        "device_type": device,
        "num_leaves": 15,
        "bagging_freq": 1,
        "bagging_fraction": 0.7,
        "oob_early_stopping_window": 5,
        "feature_fraction_bylevel": 0.5,
        **extra,
    }
    kept = check_stopped_outputs(params, X, (y > 0).astype(np.float64) if objective == "multi_label" else y)
    assert any(None in row and row[-1] is not None for row in kept)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bynode", [0.1, 1.0])
def test_wide_node_histograms(device, bynode):
    X, y = _data(rows=400, num_features=1500)
    params = {
        **BASE,
        "num_leaves": 15,
        "device_type": device,
        "wide_bynode_histograms": True,
        "feature_fraction_bylevel": 0.2,
        "feature_fraction_bynode": bynode,
    }
    booster = flc.train(params, flc.Dataset(X, y, params=params), 4)
    assert _check_model(booster, Reference(11, 1500, 1.0, 0.2, bynode)) > 20


@pytest.mark.parametrize("fractions", [(1.0, 0.5, 1.0), (1.0, 0.5, 0.4), (0.7, 0.5, 1.0), (0.7, 0.5, 0.4)])
@pytest.mark.parametrize("num_features", [NUM_FEATURES, 1100])
@pytest.mark.parametrize("quantized", [False, True])
def test_cpu_small_nodes(capsys, quantized, num_features, fractions):
    # nodes with fewer rows than bins are searched from their rows, without histograms (small_node_search.hpp)
    X, y = _data(rows=600, num_features=num_features)
    params = {
        **BASE,
        "device_type": "cpu",
        "num_leaves": 150,
        "min_data_in_leaf": 1,
        "force_col_wise": True,
        "use_quantized_grad": quantized,
        "wide_bynode_histograms": True,
        "feature_fraction": fractions[0],
        "feature_fraction_bylevel": fractions[1],
        "feature_fraction_bynode": fractions[2],
    }
    booster = flc.train(params, flc.Dataset(X, y, params=params), 4)
    assert _check_model(booster, Reference(11, num_features, *fractions)) > 400
    # a split penalty too small to change a gain keeps training on the histogram path, which must find the same splits
    histogram_path = {**params, "cegb_penalty_split": 1e-300}
    histograms = flc.train(histogram_path, flc.Dataset(X, y, params=histogram_path), 4)
    assert _strip(booster) == _strip(histograms)
    capsys.readouterr()
    flc.train({**params, "verbose": 2}, flc.Dataset(X, y, params={**params, "verbose": 2}), 4)
    searched = re.findall(r"Searched (\d+) leaves from their rows", capsys.readouterr().out)
    assert sum(map(int, searched)) > 400


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bynode", [0.4, 1.0])
def test_interaction_constraints_filter_the_level_sample(device, bynode):
    X, y = _data()
    groups = [list(range(20)), list(range(15, 40))]
    params = {
        **BASE,
        "num_leaves": 31,
        "device_type": device,
        "interaction_constraints": groups,
        "feature_fraction_bylevel": 0.5,
        "feature_fraction_bynode": bynode,
    }
    booster = flc.train(params, flc.Dataset(X, y, params=params), 5)
    reference = Reference(11, NUM_FEATURES, 1.0, 0.5, bynode)
    count = 0
    for t, tree in enumerate(booster.dump_model()["tree_info"]):
        used = dict(_splits(tree))
        for path, (feature,) in used.items():
            branch = {used[path[:d]][0] for d in range(len(path))}
            allowed = branch.union(*(g for g in groups if branch <= set(g)))
            pool = [f for f in reference.level(t, len(path)) if f in allowed]
            # the node's draw: as many as without constraints, out of what they leave of the level's sample
            key = _mix(t ^ 0x3C6EF372FE94F82B)
            for side in path:
                key = _mix(key ^ (0x6A09E667F3BCC908 if side == "L" else 0xBB67AE8584CAA73B))
            cnt = min(len(pool), _count(len(reference.level(t, len(path))), bynode))
            rng = _Random(_mix(_mix(11) ^ key) >> 32)
            assert feature in [pool[i] for i in rng.sample(len(pool), cnt)]
            count += 1
    assert count > 50


@pytest.mark.parametrize("device", DEVICES)
def test_categorical_features(device):
    rng = np.random.default_rng(1)
    X, y = _data()
    X[:, ::2] = rng.integers(0, 12, size=X[:, ::2].shape)
    y = y + X[:, ::2].sum(axis=1) % 3
    params = {
        **BASE,
        **LEVELS,
        "device_type": device,
        "feature_fraction_bylevel": 0.3,
        "feature_fraction_bynode": 0.4,
    }
    data = flc.Dataset(X, y, params=params, categorical_feature=list(range(0, NUM_FEATURES, 2)))
    assert _check_model(flc.train(params, data, 6), Reference(11, NUM_FEATURES, 1.0, 0.3, 0.4)) > 50


@pytest.mark.parametrize("device", DEVICES)
def test_era_splitting(device):
    X, y = _data()
    params = {
        **BASE,
        "num_leaves": 15,
        "device_type": device,
        "era_split_mode": "mean",
        "feature_fraction_bylevel": 0.3,
        "feature_fraction_bynode": 0.4,
    }
    data = flc.Dataset(X, y, params=params, era=np.repeat(np.arange(4), len(y) // 4))
    assert _check_model(flc.train(params, data, 5), Reference(11, NUM_FEATURES, 1.0, 0.3, 0.4)) > 30


@pytest.mark.parametrize("device", DEVICES)
def test_reset_parameter_turns_it_on(device):
    X, y = _data()
    params = {**BASE, **LEVELS, "device_type": device}
    schedule = flc.reset_parameter(feature_fraction_bylevel=[1.0] * 3 + [0.2] * 4)
    booster = flc.train(params, flc.Dataset(X, y, params=params), 7, callbacks=[schedule])
    trees = booster.dump_model()["tree_info"]
    reference = Reference(11, NUM_FEATURES, 1.0, 0.2)
    used = [{f for _, (f,) in _splits(tree)} for tree in trees]
    assert max(map(len, used[:3])) > 12
    for t in range(3, 7):
        for path, (feature,) in _splits(trees[t]):
            assert feature in reference.level(t, len(path))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("quantized", [False, True])
def test_default_changes_nothing(device, quantized):
    X, y = _data()
    for extra in ({}, {"feature_fraction": 0.5, "feature_fraction_bynode": 0.5}):
        params = {
            **BASE,
            **LEVELS,
            **extra,
            "device_type": device,
            "use_quantized_grad": quantized,
            "cuda_plan": "auto,nonquant_deterministic:on",
        }
        plain = flc.train(params, flc.Dataset(X, y, params=params), 5)
        params["feature_fraction_bylevel"] = 1.0
        assert _strip(flc.train(params, flc.Dataset(X, y, params=params), 5)) == _strip(plain)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("device", DEVICES)
def test_fuzz_against_the_reference(device, seed):
    check_random_case(device, seed)


def check_random_case(device, seed):
    """One random configuration held against the reference (also run with other seeds outside the test suite)."""
    rng = np.random.default_rng(1000 + seed)
    p = int(rng.integers(1, 90))
    n = int(rng.integers(300, 3000))
    X = rng.standard_normal((n, p)).astype(rng.choice([np.float32, np.float64]))
    y = X.sum(axis=1) + 0.3 * rng.standard_normal(n)
    if rng.random() < 0.3:
        X[rng.random(X.shape) < 0.2] = np.nan
    if rng.random() < 0.3:
        X[rng.random(X.shape) < 0.7] = 0.0
    categorical = [int(f) for f in range(p) if rng.random() < 0.2] if rng.random() < 0.3 else []
    for f in categorical:
        X[:, f] = rng.integers(0, 9, n)
    fractions = [float(rng.choice([1.0, rng.uniform(0.05, 1.0)])) for _ in range(3)]
    if fractions[1] == 1.0:
        fractions[1] = float(rng.uniform(0.05, 0.99))
    ff_seed = int(rng.integers(0, 2**31 - 1))
    params = {
        "objective": "regression",
        "device_type": device,
        "feature_fraction_seed": ff_seed,
        "feature_fraction": fractions[0],
        "feature_fraction_bylevel": fractions[1],
        "feature_fraction_bynode": fractions[2],
        "min_data_in_leaf": int(rng.integers(1, 30)),
        "max_bin": int(rng.choice([15, 63, 255])),
        "num_threads": 4,
        "verbose": -1,
    }
    growth = rng.choice(["leafwise", "levels", "oblivious"])
    if growth == "leafwise":
        params["num_leaves"] = int(rng.integers(2, 80))
    else:
        depth = int(rng.integers(1, 8))
        params.update(max_depth=depth, num_leaves=2**depth)
    if growth == "oblivious":
        params["tree_growth"] = "oblivious"
    if rng.random() < 0.5:
        params["use_quantized_grad"] = True
    if rng.random() < 0.3:
        params.update(bagging_fraction=0.6, bagging_freq=1)
    classes = 1
    if rng.random() < 0.25:
        classes = 3
        y = np.digitize(y, np.quantile(y, [0.3, 0.7]))
        params.update(objective="multiclass", num_class=classes)
    weight = rng.uniform(0.1, 3.0, n) if rng.random() < 0.3 else None
    data = flc.Dataset(X, y, weight=weight, params=params, categorical_feature=categorical).construct()
    # the sampler draws among the features the dataset kept
    kept = [f for f in range(p) if data.feature_num_bin(f) > 1]
    booster = flc.train(params, data, int(rng.integers(1, 8)))
    if len(kept) == p:
        _check_model(booster, Reference(ff_seed, p, *fractions), growth == "oblivious")


@pytest.mark.parametrize(
    "extra",
    [
        {"split_select_weights": [1.0] * NUM_FEATURES},
        {"always_split_variables": [0]},
        {"feature_groups": [0] * NUM_FEATURES},
        {"tree_mode": "vector_leaf", "objective": "multiclass", "num_class": 3},
    ],
    ids=lambda e: next(iter(e)),
)
@pytest.mark.parametrize("device", DEVICES)
def test_refused_combinations(device, extra):
    X, y = _data(rows=500)
    params = {**BASE, "device_type": device, "feature_fraction_bylevel": 0.5, **extra}
    label = np.arange(len(y)) % 3 if "num_class" in extra else y
    with pytest.raises(flc.basic.FalcataError, match="feature_fraction_bylevel"):
        flc.train(params, flc.Dataset(X, label, params=params), 2)


@pytest.mark.parametrize("device", ["cpu", pytest.param("metal", marks=needs_metal)])
def test_coupled_penalties_with_wide_node_histograms(device):
    rng = np.random.default_rng(3)
    X = rng.standard_normal((600, 1024))
    y = X[:, :60].sum(axis=1)
    params = {
        **BASE,
        "device_type": device,
        "num_leaves": 31,
        "min_data_in_leaf": 5,
        "wide_bynode_histograms": True,
        "feature_fraction_bylevel": 0.3,
        "feature_fraction_bynode": 0.4,
        "cegb_penalty_feature_coupled": [0.01] * 1024,
    }
    booster = flc.train(params, flc.Dataset(X, y, params=params), 5)
    assert _check_model(booster, Reference(11, 1024, 1.0, 0.3, 0.4)) > 50


@pytest.mark.parametrize("value", [0.0, -0.1, 1.5])
def test_range_is_checked(value):
    X, y = _data(rows=200)
    params = {**BASE, "colsample_bylevel": value}
    with pytest.raises(flc.basic.FalcataError, match="feature_fraction_bylevel"):
        flc.train(params, flc.Dataset(X, y, params=params), 1)


def _parallel_worker(rank, ports, tree_learner, queue):
    X, y = _data(rows=1200)
    part = slice(rank * 600, (rank + 1) * 600)
    params = {
        **BASE,
        "device_type": "cpu",
        "num_leaves": 15,
        "num_threads": 1,
        "tree_learner": tree_learner,
        "num_machines": 2,
        "machines": ",".join(f"127.0.0.1:{p}" for p in ports),
        "local_listen_port": ports[rank],
        "feature_fraction": 0.7,
        "feature_fraction_bylevel": 0.4,
        "feature_fraction_bynode": 0.5,
        "top_k": 2,  # voting: the votes must go to features the node may split on
        "cegb_penalty_feature_coupled": [0.01] * NUM_FEATURES,  # a cached candidate outside the level must not return
    }
    booster = flc.train(params, flc.Dataset(X[part], y[part], params=params), 4)
    queue.put(_check_model(booster, Reference(11, NUM_FEATURES, 0.7, 0.4, 0.5)))


@pytest.mark.parametrize("tree_learner", ["data", "voting"])
def test_parallel_learners(tree_learner):  # the C API refuses tree_learner=feature for every configuration
    socks = [socket.socket(socket.AF_INET, socket.SOCK_STREAM) for _ in range(2)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_parallel_worker, args=(r, ports, tree_learner, queue)) for r in range(2)]
    for proc in procs:
        proc.start()
    try:
        counts = [queue.get(timeout=120) for _ in procs]
    finally:
        for proc in procs:
            proc.join(timeout=30)
            if proc.is_alive():  # this test's own hung worker
                proc.terminate()
                proc.join()
    assert counts[0] == counts[1] > 20


@pytest.mark.parametrize("device", DEVICES)
def test_forced_splits_keep_level_keys(device, tmp_path):
    X, y = _data(rows=1000, seed=17)
    forced_path = tmp_path / "forced.json"
    forced_path.write_text(json.dumps({"feature": 0, "threshold": 0.0, "left": {"feature": 1, "threshold": 0.0}}))
    params = {
        **BASE,
        "device_type": device,
        "num_leaves": 15,
        "feature_fraction_bylevel": 0.3,
        "feature_fraction_bynode": 0.5,
        "forcedsplits_filename": str(forced_path),
    }
    booster = flc.train(params, flc.Dataset(X, y, params=params), 5)
    reference = Reference(11, NUM_FEATURES, 1.0, 0.3, 0.5)
    checked = 0
    for t, tree in enumerate(booster.dump_model()["tree_info"]):
        for path, feats in _splits(tree):
            if path in ("", "L"):
                continue
            assert set(feats) <= set(reference.node(t, path))
            checked += 1
    assert checked >= 20


@pytest.mark.parametrize("device", ["cpu", pytest.param("metal", marks=needs_metal)])
def test_wide_bins_over_256(device):
    X, y = _data(rows=2000, seed=23)
    params = {
        **BASE,
        **LEVELS,
        "device_type": device,
        "max_bin": 511,
        "feature_fraction": 0.7,
        "feature_fraction_bylevel": 0.3,
        "feature_fraction_bynode": 0.4,
    }
    booster = flc.train(params, flc.Dataset(X, y, params=params), 5)
    assert _check_model(booster, Reference(11, NUM_FEATURES, 0.7, 0.3, 0.4)) > 30


@pytest.mark.parametrize("device", ["cpu", pytest.param("metal", marks=needs_metal)])
@pytest.mark.parametrize("mode", ["multiclass", "rf"])
def test_reset_parameter_turns_it_on_concurrent_handover(device, mode):
    X, y = _data(rows=1500, seed=21)
    if mode == "multiclass":
        label = np.digitize(y, np.quantile(y, [0.33, 0.66]))
        params = {**BASE, **LEVELS, "objective": "multiclass", "num_class": 3, "device_type": device}
        trees_per_iter = 3
    else:
        label = y
        params = {
            **BASE,
            **LEVELS,
            "boosting": "rf",
            "bagging_fraction": 0.6,
            "bagging_freq": 1,
            "device_type": device,
        }
        trees_per_iter = 1
    schedule = flc.reset_parameter(feature_fraction_bylevel=[1.0] * 3 + [0.25] * 4)
    booster = flc.train(params, flc.Dataset(X, label, params=params), 7, callbacks=[schedule])
    trees = booster.dump_model()["tree_info"]
    reference = Reference(11, NUM_FEATURES, 1.0, 0.25)
    checked = 0
    for t in range(3 * trees_per_iter, len(trees)):
        for path, feats in _splits(trees[t]):
            assert set(feats) <= set(reference.level(t, len(path)))
            checked += 1
    assert checked > 20


@pytest.mark.parametrize("device", ["cpu", pytest.param("metal", marks=needs_metal)])
def test_shared_ensemble_feature_sampling_with_bylevel(device):
    X, y = _data(rows=1200, seed=29)
    params = {
        **BASE,
        **LEVELS,
        "device_type": device,
        "feature_fraction": 0.6,
        "feature_fraction_bylevel": 0.4,
        "feature_fraction_bynode": 0.5,
    }
    seeds = [3, 11, 12345]
    ensemble = flc.Ensemble(
        params=params,
        members=[{"feature_fraction_seed": s} for s in seeds],
        num_boost_round=5,
        feature_sampling="shared_per_iter",
    ).fit(flc.Dataset(X, y, params=params))
    # Shared tree sample uses base_config's seed (11); each member draws its own level/node samples from that pool.
    shared_trees = Reference(11, NUM_FEATURES, 0.6, 0.4, 0.5).trees
    for seed, booster in zip(seeds, ensemble.boosters_, strict=True):
        ref = Reference(seed, NUM_FEATURES, 0.6, 0.4, 0.5)
        ref.trees = shared_trees
        assert _check_model(booster, ref) >= 20
