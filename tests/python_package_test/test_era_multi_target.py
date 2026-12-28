"""era_split_mode, era_corr and era_sharpe with several targets and vector leaves (#1075).

The expected trees, gradients and metrics come from the numpy reference below, or from single-target training.
"""

import os
import pickle

import numpy as np
import pytest

import falcata as flc

DEVICES = ["cpu", "cuda"] if os.environ.get("TASK") == "cuda" else ["cpu"]
MODES = ["mean", "boltzmann", "directional", "directional_gain"]
EPS = 1e-15


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def make_data(n=600, num_class=3, num_eras=8, seed=0, missing=(0.0, 0.0, 0.0)):
    """Integer features, so that every value is one bin; feature 2 has NaN. Some signals change sign between eras."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 9, size=(n, 5)).astype(np.float64)
    X[rng.random(n) < 0.15, 2] = np.nan
    era = np.sort(rng.integers(0, num_eras, n)).astype(np.int32)
    flips = rng.choice([-1.0, 1.0], size=(num_eras, 5), p=[0.3, 0.7])
    flips[:, 0] = 1.0
    effects = np.where(np.isnan(X), 6.0, X) * flips[era]
    Y = effects @ rng.standard_normal((5, num_class)) * 0.3 + rng.normal(size=(n, num_class))
    for t, rate in enumerate(missing[:num_class]):
        Y[rng.random(n) < rate, t] = np.nan
    return X, Y.astype(np.float32), era


def make_params(device, mode="none", num_class=3, **extra):
    params = {
        "objective": "multi_regression",
        "num_class": num_class,
        "tree_mode": "vector_leaf",
        "era_split_mode": mode,
        "device_type": device,
        "num_leaves": 6,
        "learning_rate": 0.3,
        "min_data_in_leaf": 5,
        "min_data_in_bin": 1,
        "min_sum_hessian_in_leaf": 1e-3,
        "lambda_l2": 0.5,
        "metric": "none",
        "seed": 3,
        "verbosity": -1,
    }
    if num_class == 1:
        params.update(objective="regression", tree_mode="scalar")
    params.update(extra)
    return params


def train(params, X, Y, era, rounds=1, weight=None):
    return flc.train(params, flc.Dataset(X, Y, weight=weight, era=era, params=params), rounds)


# ---- numpy reference -------------------------------------------------------------------------------------------------


def _direction(gl, hl, gr, hr, l2, min_gap=0.0):
    left, right = -gl / (hl + l2), -gr / (hr + l2)
    tolerance = np.maximum(1e-12 * np.maximum(np.abs(left), np.abs(right)), min_gap)
    return (left > right + tolerance).astype(int) - (left < right - tolerance).astype(int)


def _mode_score(gains, plane_gain, pool_direction, directions, target_eras, node_h, params):
    """(primary, secondary) score from the per-era gains, or None."""
    mode, mean_gain, pool_gain = params["era_split_mode"], gains.mean() * node_h, plane_gain.sum()
    if mode == "mean":
        return mean_gain, pool_gain
    if mode == "boltzmann":
        if mean_gain <= 0:
            return 0.0, pool_gain
        weights = np.exp(params.get("era_split_beta", -1.0) * gains / gains.mean())
        return (weights * gains).sum() / weights.sum() * node_h, pool_gain
    # agreement: per target, net fraction of its eras that split in the pooled direction; pooled gains as weights
    agreeing = np.maximum(0, pool_direction * directions) / np.maximum(target_eras, params.get("era_split_min_eras", 2))
    weights = np.maximum(plane_gain, 0.0)
    agreement = (weights * agreeing).sum() / weights.sum()
    if np.ptp(agreeing[weights > 0]) == 0:
        agreement = agreeing[weights > 0][0]  # without rounding, so that equal agreements tie
    if agreement <= 0:
        return None
    if mode == "directional":
        return agreement, mean_gain
    return mean_gain * agreement ** params.get("era_split_directional_power", 2.0), agreement


def _target_gain(gl, hl, gr, hr, l2, unlabelled):
    """Per target; 0 where a child has no labels of the target."""
    both = (hl > unlabelled) & (hr > unlabelled)
    hl, hr = np.where(both, hl, 1.0), np.where(both, hr, 1.0)
    return both * (gl**2 / (hl + l2) + gr**2 / (hr + l2) - (gl + gr) ** 2 / (hl + hr + l2)), both


def _score_split(g, own_h, h, bucket, left, params):
    """(primary, secondary, pooled gain) of one split of the rows of a leaf, or None.

    g, own_h: (rows, targets), h: (rows,), the Hessian that the targets share for the limits and the weight of an era.
    """
    l2, right = params["lambda_l2"], ~left
    left_h, right_h = h[left].sum(), h[right].sum()
    if (
        min((h[left] != 0).sum(), (h[right] != 0).sum()) < params["min_data_in_leaf"]  # rows with a label
        or min(left_h, right_h) < params["min_sum_hessian_in_leaf"]
    ):
        return None
    unlabelled = 1e-9 * h.sum()
    pooled = g[left].sum(axis=0), own_h[left].sum(axis=0), g[right].sum(axis=0), own_h[right].sum(axis=0)
    plane_gain, both = _target_gain(*pooled, l2, unlabelled)
    if plane_gain.sum() <= 0:
        return None

    left_g, own_left, right_g, own_right = pooled
    min_gap = 1e-5 * np.abs(left_g / (own_left + l2) - right_g / (own_right + l2))
    gains, directions, target_eras = [], np.zeros(g.shape[1], dtype=int), np.zeros(g.shape[1], dtype=int)
    for e in np.unique(bucket):
        in_left, in_right = left & (bucket == e), right & (bucket == e)
        era_hl, era_hr = h[in_left].sum(), h[in_right].sum()
        if era_hl <= EPS or era_hr <= EPS:
            continue
        era = g[in_left].sum(axis=0), own_h[in_left].sum(axis=0), g[in_right].sum(axis=0), own_h[in_right].sum(axis=0)
        gain, active = _target_gain(*era, l2, unlabelled)
        gains.append(max(0.0, gain.sum()) / (era_hl + era_hr))
        directions += active * _direction(*era, l2, min_gap)
        target_eras += active
    if len(gains) < params.get("era_split_min_eras", 2):
        return None
    pool_direction = both * _direction(*pooled, l2)
    score = _mode_score(np.array(gains), plane_gain, pool_direction, directions, target_eras, h.sum(), params)
    return None if score is None else (*score, plane_gain.sum())


def _best_split(X, g, own_h, h, bucket, rows, params):
    best = None
    for f in range(X.shape[1]):
        x = X[rows, f]
        nan = np.isnan(x)
        for default_left in (True, False) if np.isnan(X[:, f]).any() else (True,):
            for value in np.unique(X[~np.isnan(X[:, f]), f]):
                left = np.where(nan, default_left, x <= value)
                score = _score_split(g[rows], own_h[rows], h[rows], bucket[rows], left, params)
                # the first of equal candidates wins, as they are visited in the documented tie-break order
                if score is not None and (best is None or score > best[0]):
                    best = (score, left)
    return best


def reference_tree(X, g, h, era, params, plane_g=None, plane_h=None):
    """Leaf-wise era-aware vector-leaf tree: the predicted value of every (row, target)."""
    plane_g = g if plane_g is None else plane_g
    plane_h = h.mean(axis=1) if plane_h is None else plane_h
    num_eras = era.max() + 1
    buckets = min(num_eras, params.get("era_split_buckets", 16))
    bucket = era if num_eras <= buckets else era.astype(np.int64) * buckets // num_eras
    leaves = [np.arange(len(X))]
    splits = [_best_split(X, plane_g, h, plane_h, bucket, leaves[0], params)]
    while len(leaves) < params["num_leaves"]:
        candidates = [i for i, split in enumerate(splits) if split is not None]
        if not candidates:
            break
        i = max(candidates, key=lambda j: splits[j][0])
        rows, left = leaves[i], splits[i][1]
        leaves[i] = rows[left]
        leaves.append(rows[~left])
        splits[i] = _best_split(X, plane_g, h, plane_h, bucket, leaves[i], params)
        splits.append(_best_split(X, plane_g, h, plane_h, bucket, leaves[-1], params))
    out = np.zeros_like(g)
    for rows in leaves if len(leaves) > 1 else []:  # without any split, the first tree is the initial score 0
        denominator = h[rows].sum(axis=0) + params["lambda_l2"]
        out[rows] = -g[rows].sum(axis=0) / denominator
    return out


def era_corr_gradients(score, y, w, era, kind, corr_eps=1e-2, sharpe_eps=1e-2, min_weight=0.1):
    """Gradient, Hessian of one target; w is 0 where the label is missing."""
    stats = {}
    for e in np.unique(era):
        rows = np.flatnonzero((era == e) & (w > 0))
        if len(rows) < 2 or np.ptp(y[rows]) == 0:
            continue
        we = w[rows] / w[rows].sum()
        y_hat = y[rows] - we @ y[rows]
        y_hat /= np.sqrt(we @ y_hat**2)
        s = score[rows] - we @ score[rows]
        std = np.sqrt(we @ s**2 + corr_eps**2)
        stats[e] = (rows, y_hat, s / std, std, (we * s) @ y_hat / std)
    g, h = np.zeros_like(score), np.zeros_like(score)
    if len(stats) < (2 if kind == "era_sharpe" else 1):
        return g, h
    r = np.array([st[4] for st in stats.values()])
    u = np.ones(len(r))
    if kind == "era_sharpe":
        u = np.maximum(min_weight, 1 - r.mean() / (r.var() + sharpe_eps**2) * (r - r.mean()))
        u /= u.mean()
    for (rows, y_hat, s_norm, std, corr), weight in zip(stats.values(), u, strict=True):
        scale = weight * w[rows] / w[rows].sum() / std
        g[rows] = -scale * (y_hat - corr * s_norm)
        h[rows] = scale / std * max(corr, CURVATURE_FLOOR)
    total = sum(w[st[0]].sum() for st in stats.values())
    norm = total / h.sum()
    return g * norm, h * norm


CURVATURE_FLOOR = 0.05


def era_metric(pred, Y, era, kind, weight=None):
    values = []
    for t in range(Y.shape[1]):
        corrs = []
        for e in np.unique(era):
            rows = (era == e) & ~np.isnan(Y[:, t])
            if rows.sum() < 2 or np.ptp(Y[rows, t]) == 0:
                continue
            w = np.ones(rows.sum()) if weight is None else weight[rows]
            cov = np.cov(pred[rows, t], Y[rows, t], aweights=w)
            corrs.append(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]) if cov[0, 0] > 0 else 0.0)
        if corrs:
            values.append(np.mean(corrs) if kind == "era_corr" else np.mean(corrs) / np.std(corrs, ddof=1))
    return np.mean(values)


# ---- era_split_mode --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("mode", MODES)
def test_era_split_vector_tree_equals_numpy_reference(device, mode, masked):
    X, Y, era = make_data(missing=(0.1, 0.5, 0.0) if masked else (0.0, 0.0, 0.0))
    for extra in ({}, {"era_split_buckets": 3, "era_split_min_eras": 3}, {"target_weights": [1.0, 0.0, 4.0]}):
        params = make_params(device, mode, boost_from_average=False, learning_rate=1.0, era_split_beta=-2.0, **extra)
        labelled = ~np.isnan(Y)
        g, h = np.where(labelled, -np.nan_to_num(Y), 0.0).astype(np.float64), labelled.astype(np.float64)
        w = np.array(extra.get("target_weights", [1.0, 1.0, 1.0]))
        expected = reference_tree(X, g, h, era, params, g * np.sqrt(w), (h * w).sum(axis=1) / w.sum())
        np.testing.assert_allclose(train(params, X, Y, era).predict(X), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("mode", MODES)
def test_equal_targets_give_the_scalar_era_tree(device, mode):
    X, Y, era = make_data(seed=4)
    y = Y[:, 0]
    expected = train(make_params(device, mode, num_class=1), X, y, era, rounds=5).predict(X)
    pred = train(make_params(device, mode), X, np.column_stack([y, y, y]), era, rounds=5).predict(X)
    np.testing.assert_allclose(pred, np.column_stack([expected] * 3), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("mode", ["none", *MODES])
@pytest.mark.parametrize("objective", ["multi_regression", "era_corr", "era_sharpe"])
@pytest.mark.parametrize(
    "boosting",
    [
        {"boosting": "dart", "drop_rate": 0.5, "skip_drop": 0.2},
        {"boosting": "dart", "drop_rate": 0.5, "xgboost_dart_mode": True},
        {"boosting": "rf", "feature_fraction": 0.6},
    ],
    ids=["dart", "dart_xgboost", "rf"],
)
def test_equal_targets_give_the_scalar_model_of_dart_and_forests(device, boosting, objective, mode):
    X, Y, era = make_data(seed=4)
    y = Y[:, 0]
    if boosting["boosting"] == "rf" and objective != "multi_regression":
        with pytest.raises(flc.basic.FalcataError, match="only supported with boosting=gbdt or dart"):
            train(make_params(device, mode, objective=objective, **boosting), X, Y, era)
        return
    single = "regression" if objective == "multi_regression" else objective
    expected = train(make_params(device, mode, num_class=1, objective=single, **boosting), X, y, era, 6).predict(X)
    pred = train(make_params(device, mode, objective=objective, **boosting), X, np.tile(y[:, None], 3), era, 6)
    np.testing.assert_allclose(pred.predict(X), np.column_stack([expected] * 3), rtol=1e-4, atol=1e-5)
    assert np.ptp(expected) > 0


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "extra",
    [
        {"objective": "multiclass"},
        {"objective": "multiclassova"},
        {"objective": "multi_label"},
        {"objective": "multi_quantile", "quantile_alpha": [0.2, 0.5, 0.8]},
        {"sketch_method": "random_proj", "sketch_outputs": 2},
        {"sketch_method": "top_k", "sketch_outputs": 2, "target_weights": [1.0, 2.0, 3.0]},
        {"use_quantized_grad": True},
        {"bagging_fraction": 0.6, "bagging_freq": 1, "feature_fraction": 0.6},
    ],
    ids=lambda extra: "-".join(str(v) for v in extra.values()),
)
def test_era_split_vector_leaves_train_with(device, mode, extra):
    X, Y, era = make_data(n=1200)
    objective = extra.get("objective", "multi_regression")
    y = {
        "multiclass": Y.argmax(axis=1),
        "multiclassova": Y.argmax(axis=1),
        "multi_label": (Y > 0).astype(np.float32),
        "multi_quantile": Y[:, 0],
    }.get(objective, Y)
    metric = {"multi_regression": "multi_rmse", "multi_label": "multi_binary_logloss"}.get(objective, objective)
    metric = "multi_logloss" if objective.startswith("multiclass") else metric
    params = make_params(device, mode, num_leaves=15, **{**extra, "metric": metric})
    data = flc.Dataset(X, y, era=era, params=params)
    history = {}
    bst = flc.train(
        params, data, 15, valid_sets=[data], valid_names=["train"], callbacks=[flc.record_evaluation(history)]
    )
    values = history["train"][metric]
    assert values[-1] < 0.99 * values[0]
    assert all(tree["num_leaves"] > 1 for tree in bst.dump_model()["tree_info"])
    np.testing.assert_allclose(flc.Booster(model_str=bst.model_to_string()).predict(X), bst.predict(X))


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs CUDA")
@pytest.mark.parametrize("mode", MODES)
def test_era_split_cuda_equals_cpu(mode):
    X, Y, era = make_data(n=2000, missing=(0.2, 0.0, 0.6), seed=9)
    preds = [train(make_params(d, mode, num_leaves=15), X, Y, era, rounds=10).predict(X) for d in ("cpu", "cuda")]
    np.testing.assert_allclose(preds[1], preds[0], rtol=1e-4, atol=1e-4)


def _node_counts(tree):
    """Rows of every leaf, and of every split as the sum of its children, as stored in the tree."""
    leaves, splits = {}, []

    def rows(node):
        if "leaf_index" in node:
            leaves[node["leaf_index"]] = node["leaf_count"]
            return node["leaf_count"]
        total = rows(node["left_child"]) + rows(node["right_child"])
        splits.append((node["internal_count"], total))
        return total

    return leaves, splits, rows(tree["tree_structure"])


@pytest.mark.parametrize("objective", ["multi_regression", "era_corr"])
@pytest.mark.parametrize("mode", ["none", *MODES])
def test_trees_store_the_rows_of_their_nodes(device, mode, objective):
    """Rows without any label count for no split, but they are rows of the node: TreeSHAP and refits use these counts."""
    X, Y, era = make_data(n=900, missing=(0.0, 0.3, 0.6))
    Y[::3] = np.nan
    bst = train(make_params(device, mode, objective=objective), X, Y, era, rounds=3)
    routed = bst.predict(X, pred_leaf=True).reshape(len(X), -1)
    for it, tree in enumerate(bst.dump_model()["tree_info"]):
        leaves, splits, total = _node_counts(tree)
        assert total == len(X)
        assert len(leaves) > 1
        assert [leaves[leaf] for leaf in range(len(leaves))] == np.bincount(routed[:, it].astype(int)).tolist()
        assert all(stored == children for stored, children in splits)


def test_metric_without_a_usable_target_warns(device, capfd):
    X, Y, era = make_data()
    params = make_params(device, objective="era_corr", metric="era_corr", verbosity=0)
    data = flc.Dataset(X, Y, era=era, params=params)
    empty = flc.Dataset(X, np.full_like(Y, np.nan), era=era, reference=data)
    history = {}
    flc.train(params, data, 2, valid_sets=[data, empty], callbacks=[flc.record_evaluation(history)])
    captured = capfd.readouterr()
    assert (captured.out + captured.err).count("no target has an era with at least 2 labelled rows") == 1
    assert np.isnan(history["valid_1"]["era_corr"]).all()
    assert np.isfinite(history["training"]["era_corr"]).all()


# ---- era_corr, era_sharpe ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("objective", ["era_corr", "era_sharpe"])
def test_scalar_trees_equal_single_target_training(device, objective, weighted):
    X, Y, era = make_data(missing=(0.0, 0.3, 0.7))
    weight = np.random.default_rng(1).uniform(0.5, 2.0, len(X)).astype(np.float32) if weighted else np.ones(len(X))
    params = make_params(device, objective=objective, tree_mode="scalar")
    pred = train(params, X, Y, era, rounds=6, weight=weight if weighted else None).predict(X)
    for t in range(3):
        labelled = ~np.isnan(Y[:, t])
        single = {**params, "num_class": 1}
        expected = train(single, X, np.nan_to_num(Y[:, t]), era, rounds=6, weight=weight * labelled).predict(X)
        np.testing.assert_allclose(pred[:, t], expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("mode", ["none", "directional_gain"])
@pytest.mark.parametrize("objective", ["era_corr", "era_sharpe"])
def test_vector_leaves_are_newton_steps_of_the_era_objective(device, objective, mode):
    X, Y, era = make_data(missing=(0.0, 0.3, 0.7))
    params = make_params(device, mode, objective=objective)
    bst = train(params, X, Y, era, rounds=4)
    labelled = ~np.isnan(Y)
    for it in range(4):
        score = bst.predict(X, num_iteration=it).reshape(Y.shape) if it > 0 else np.zeros(Y.shape)
        step = bst.predict(X, start_iteration=it, num_iteration=1)
        leaf = bst.predict(X, start_iteration=it, num_iteration=1, pred_leaf=True).reshape(len(X), -1)[:, 0]
        for t in range(3):
            y, w = np.nan_to_num(Y[:, t]).astype(np.float64), labelled[:, t].astype(np.float64)
            g, h = era_corr_gradients(score[:, t], y, w, era, objective)
            values = -np.bincount(leaf, g) / (np.bincount(leaf, h) + params["lambda_l2"]) * params["learning_rate"]
            np.testing.assert_allclose(step[:, t], values[leaf], rtol=2e-3, atol=1e-5)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("objective", ["multi_regression", "era_corr"])
def test_metrics_average_the_targets_over_their_labelled_rows(device, objective, weighted):
    X, Y, era = make_data(missing=(0.0, 0.3, 0.7))
    weight = np.random.default_rng(1).uniform(0.5, 2.0, len(X)).astype(np.float32) if weighted else None
    params = make_params(device, objective=objective, metric=["era_corr", "era_sharpe"])
    data = flc.Dataset(X, Y, weight=weight, era=era, params=params)
    history = {}
    bst = flc.train(
        params, data, 5, valid_sets=[data], valid_names=["train"], callbacks=[flc.record_evaluation(history)]
    )
    for kind in ("era_corr", "era_sharpe"):
        expected = era_metric(bst.predict(X), Y, era, kind, weight)
        np.testing.assert_allclose(history["train"][kind][-1], expected, rtol=1e-4)


@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
def test_custom_metric_gets_every_target(device, tree_mode):
    X, Y, era = make_data()
    params = make_params(device, objective="era_corr", tree_mode=tree_mode)
    data = flc.Dataset(X, Y, era=era, params=params)
    seen = []

    def feval(pred, _):
        seen.append(np.array(pred))
        return "x", 0.0, True

    bst = flc.train(params, data, 3, valid_sets=[data], feval=feval)
    np.testing.assert_allclose(seen[-1].reshape(Y.shape, order="F" if seen[-1].ndim == 1 else "C"), bst.predict(X))


def test_unrelated_missing_label_does_not_change_leaf_values(device):
    X, Y, era = make_data()
    weight = np.ones(len(X))
    weight[7] = 0.0
    params = make_params(device, objective="era_corr", min_sum_hessian_in_leaf=5.0, lambda_l2=0.0)
    expected = train(params, X, Y, era, weight=weight).predict(X)
    Y[7, 0] = np.nan
    np.testing.assert_allclose(train(params, X, Y, era, weight=weight).predict(X), expected, rtol=1e-6)


def test_target_without_usable_eras_predicts_zero(device):
    X, Y, era = make_data()
    Y[era != 2, 1] = np.nan  # one era: enough for era_corr, not for era_sharpe
    Y[:, 2] = np.nan
    for tree_mode in ("scalar", "vector_leaf"):
        for objective, usable in (("era_corr", 2), ("era_sharpe", 1)):
            pred = train(make_params(device, objective=objective, tree_mode=tree_mode), X, Y, era, rounds=3).predict(X)
            assert (np.ptp(pred[:, :usable], axis=0) > 0).all()
            assert (pred[:, usable:] == 0).all()


def test_models_survive_saving_and_continue_training(device, tmp_path):
    X, Y, era = make_data(missing=(0.0, 0.3, 0.7))
    params = make_params(device, "directional", objective="era_sharpe")
    bst = train(params, X, Y, era, rounds=4)
    bst.save_model(tmp_path / "model.txt")
    for other in (flc.Booster(model_file=tmp_path / "model.txt"), pickle.loads(pickle.dumps(bst))):
        np.testing.assert_allclose(other.predict(X), bst.predict(X))
    full = train(params, X, Y, era, rounds=8)
    more = flc.train(params, flc.Dataset(X, Y, era=era, params=params), 4, init_model=bst)
    np.testing.assert_allclose(more.predict(X), full.predict(X), rtol=1e-3, atol=1e-4)


# ---- what is still rejected --------------------------------------------------------------------------------------------


def test_unsupported_configurations_are_rejected(device):
    X, Y, era = make_data()
    inf = Y.copy()
    inf[3, 1] = np.inf
    inf_and_nan = inf.copy()
    inf_and_nan[5, 0] = np.nan
    nan = np.full_like(Y, np.nan)
    era_corr = {"objective": "era_corr"}
    cases = [
        (make_params(device, **era_corr), Y[:, :2], "expects 1800 label values"),
        (make_params(device, **era_corr), inf, "finite labels|non-finite label"),
        (make_params(device, **era_corr), inf_and_nan, "non-finite label"),
        (make_params(device, metric="multi_logloss", **era_corr), Y, "only supports the era_corr"),
        (make_params(device, **era_corr), nan, "no target has enough eras"),
        (make_params(device, num_class=1, **era_corr), Y[:, 0] * np.nan, "finite labels"),
        (make_params(device, num_class=1, **era_corr), Y, "takes one label per row"),
        (make_params(device, "mean", num_class=1, tree_mode="vector_leaf"), Y[:, 0], "needs num_class > 1"),
        (
            make_params(device, objective="multiclass", metric="era_corr"),
            Y.argmax(axis=1),
            "one label column per output",
        ),
        (make_params(device, tree_mode="scalar", target_weights=[1, 1, 2], **era_corr), Y, "target_weights"),
        (make_params(device, "mean", categorical_feature=[0]), Y, "numerical features only"),
    ]
    not_in_vector_era_search = {
        "lambda_l1": 1.0,
        "path_smooth": 1.0,
        "max_delta_step": 1.0,
        "feature_fraction_bynode": 0.5,
        "post_prune_gamma": 1.0,
        "extra_trees": True,
        "monotone_constraints": [1, 0, 0, 0, 0],
        "interaction_constraints": [[0, 1], [2, 3, 4]],
        "missing_value_policy": "local_imputation",
        "feature_fraction_bylevel": 0.5,
        "cat_random_search": 4,
        "split_select_weights": [0.0, 1.0, 1.0, 1.0, 1.0],
        "always_split_variables": [1],
        "feature_groups": [0, 0, 1, 1, 2],
        "feature_group_weights": [0.5, 1.0, 1.0],
    }
    for name, value in not_in_vector_era_search.items():
        pattern = name.replace("_", "[_ ]")
        cases.append((make_params(device, "mean", **{name: value}), Y, f"support.*{pattern}"))
    for params, y, message in cases:
        with pytest.raises(flc.basic.FalcataError, match=message):
            train(params, X, y, era)
    with pytest.raises(flc.basic.FalcataError, match="requires"):
        flc.train(make_params(device, "mean"), flc.Dataset(X, Y), 1)


@pytest.mark.parametrize("objective", ["multi_regression", "era_corr"])
@pytest.mark.parametrize("mode", MODES)
def test_splits_ignore_a_feature_that_only_tells_which_labels_are_missing(device, mode, objective):
    rng = np.random.default_rng(3)
    n = 4000
    X = np.column_stack([rng.integers(0, 2, n), rng.integers(0, 16, n)]).astype(np.float64)
    era = np.sort(rng.integers(0, 8, n)).astype(np.int32)
    signal = np.where(X[:, 1] < 8, -1.0, 1.0)
    Y = (np.column_stack([signal, signal, signal]) + rng.normal(0.0, 0.1, (n, 3)) + 5.0).astype(np.float32)
    Y[X[:, 0] == 1, 1:] = np.nan
    params = make_params(device, mode, objective=objective, boost_from_average=False, num_leaves=2, min_data_in_leaf=20)
    booster = train(params, X, Y, era)
    assert booster.feature_importance("split").tolist() == [0, 1]


# ---- random configurations -------------------------------------------------------------------------------------------


def _fuzz_case(seed, device):
    """One random configuration: the first tree against the numpy reference, or era_corr/era_sharpe gradients."""
    rng = np.random.default_rng(seed)
    num_class = int(rng.integers(2, 7))
    num_eras = int(rng.integers(2, 25))
    missing = rng.choice([0.0, 0.0, 0.2, 0.6, 0.95], size=num_class)
    n = int(rng.integers(150, 1200))
    X, Y, era = make_data(n, num_class, num_eras, seed, missing)
    weight = rng.uniform(0.2, 3.0, n).astype(np.float32) if rng.random() < 0.4 else None
    if weight is not None:
        weight[rng.random(n) < 0.1] = 0.0
    objective = str(rng.choice(["multi_regression", "multi_regression", "era_corr", "era_sharpe"]))
    params = make_params(
        device,
        str(rng.choice(MODES)),
        num_class,
        objective=objective,
        boost_from_average=False,
        learning_rate=1.0,
        num_leaves=int(rng.integers(2, 12)),
        lambda_l2=float(rng.choice([0.1, 1.0, 10.0])),
        min_data_in_leaf=1,
        min_sum_hessian_in_leaf=float(rng.choice([1e-3, 3.05])),
        era_split_buckets=int(rng.integers(3, 20)),
        era_split_min_eras=int(rng.integers(1, 4)),
        era_split_beta=float(rng.uniform(-3.0, 3.0)),
        era_split_directional_power=float(rng.choice([0.5, 1.0, 2.0])),
    )
    w = np.ones(num_class)
    if rng.random() < 0.3:
        w = rng.choice([0.0, 0.5, 1.0, 3.0], size=num_class)
        w[0] = 1.0
        params["target_weights"] = w.tolist()
    labelled = ~np.isnan(Y)
    row_weight = np.ones(n) if weight is None else weight.astype(np.float64)
    if objective == "multi_regression":
        h = labelled * row_weight[:, None]
        g = -np.nan_to_num(Y).astype(np.float64) * h
    else:
        columns = []
        for t in range(num_class):
            columns.append(
                era_corr_gradients(
                    np.zeros(n), np.nan_to_num(Y[:, t]).astype(np.float64), row_weight * labelled[:, t], era, objective
                )
            )
        g, h = (np.column_stack(c) for c in zip(*columns, strict=True))
    expected = reference_tree(X, g, h, era, params, g * np.sqrt(w), (h * w).sum(axis=1) / w.sum())
    pred = train(params, X, Y, era, weight=weight).predict(X)
    np.testing.assert_allclose(pred, expected, rtol=2e-3, atol=1e-3 * max(1.0, np.abs(expected).max()))


@pytest.mark.parametrize("seed", range(12))
def test_random_configurations_match_the_reference(device, seed):
    _fuzz_case(seed, device)


@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
def test_feature_view_uses_the_eras_of_the_training_data(device, tree_mode):
    X, Y, era = make_data()
    params = make_params(device, "directional", tree_mode=tree_mode)
    if device == "cuda":
        params["cuda_plan"] = "auto,nonquant_deterministic:on"
    data = flc.Dataset(X, Y, era=era, params=params, free_raw_data=False).construct()
    models = []
    for view_era in (era, None):
        view = flc.Dataset(X[:, ::-1], Y, era=view_era, reference=data, params=params).construct()
        booster = flc.Booster(params, data)
        booster.set_feature_views([data, view])
        for _ in range(4):
            booster.update()
        models.append(booster.model_to_string())
    assert models[0] == models[1]


def test_random_sketches_skip_targets_without_usable_eras(device):
    X, Y, era = make_data(num_class=1)
    Y = np.concatenate([Y, np.zeros((len(Y), 19), np.float32)], axis=1)  # constant: no correlation to improve
    params = make_params(device, num_class=20, objective="era_corr", sketch_method="random_sample", sketch_outputs=2)
    booster = train(params, X, Y, era, rounds=5)
    assert all(tree["num_leaves"] > 1 for tree in booster.dump_model()["tree_info"])


def test_subset_without_the_missing_labels_is_not_rejected(device):
    X, Y, era = make_data()
    Y[-1, 1] = np.nan
    params = make_params(device, num_class=3, objective="era_corr")
    data = flc.Dataset(X, Y, era=era, params=params, free_raw_data=False).construct()
    rows = np.flatnonzero(era < 7)
    assert flc.train(params, data.subset(rows), 2).num_trees() == 2


@pytest.mark.parametrize("objective", ["multi_regression", "era_corr"])
@pytest.mark.parametrize("mode", ["none", "mean", "directional", "boltzmann"])
def test_vector_leaves_ignore_rows_without_any_label(device, mode, objective):
    # the default min_data_in_leaf must not count them; every era keeps some labels, so the buckets stay the same
    X, Y, era = make_data(n=3000)
    unlabelled = (X[:, 0] > np.nanmedian(X[:, 0])) & (np.arange(len(X)) % 5 != 0)
    Y[unlabelled] = np.nan
    params = make_params(device, mode, num_class=3, objective=objective, num_leaves=31)
    for name in ("min_data_in_leaf", "min_sum_hessian_in_leaf"):
        params.pop(name, None)
    data = flc.Dataset(X, Y, era=era, params=params, free_raw_data=False).construct()
    masked = flc.train(params, data, 5)
    dropped = flc.train(params, data.subset(np.flatnonzero(~unlabelled)), 5)
    assert masked.dump_model()["tree_info"][0]["num_leaves"] > 3
    np.testing.assert_allclose(masked.predict(X), dropped.predict(X), rtol=1e-4, atol=1e-4)
