# coding: utf-8
"""Multi-target vector-leaf trees with boosting=dart and boosting=rf, on the CPU and CUDA.

The references: the scalar learner where only one target has a gradient, leaf outputs recomputed from the rows, and
the scores kept during training against the predictions of the finished model.
"""

import os

import numpy as np
import pytest

import falcata as lgb

from .test_vector_leaf_regularization import _node_features, _root_key

_CUDA = pytest.param(
    "cuda",
    marks=pytest.mark.skipif(
        os.environ.get("TASK", "") != "cuda", reason="requires CUDA-enabled Falcata build (set TASK=cuda)"
    ),
)
DEVICES = pytest.mark.parametrize("device", ["cpu", _CUDA])

DART = {"boosting": "dart", "drop_rate": 0.5, "skip_drop": 0.2, "learning_rate": 0.3}
FOREST = {"boosting": "rf", "bagging_freq": 1, "bagging_fraction": 0.7, "feature_fraction": 0.8}
MODES = pytest.mark.parametrize(
    "mode",
    [
        DART,
        {**DART, "xgboost_dart_mode": True},
        {**DART, "uniform_drop": True, "bagging_freq": 1, "bagging_fraction": 0.6},
        {**DART, "feature_fraction": 0.5},
        FOREST,
        {**FOREST, "bagging_fraction": 0.4},
    ],
    ids=["dart", "dart-xgboost", "dart-uniform-bagging", "dart-feature-fraction", "rf", "rf-small-bag"],
)


ALPHAS = [0.2, 0.5, 0.8]


def _data(n=1500, num_targets=3, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    X[rng.random((n, 8)) < 0.05] = np.nan
    F = np.nan_to_num(X)
    Y = F @ rng.normal(size=(8, num_targets)) + np.sin(3 * F[:, :1]) + rng.normal(scale=0.2, size=(n, num_targets))
    return X, Y + 0.7


def _params(device, num_targets, **extra):
    return {
        "objective": "multi_regression",
        "tree_mode": "vector_leaf",
        "num_class": num_targets,
        "num_leaves": 12,
        "min_data_in_leaf": 10,
        "device_type": device,
        "cuda_plan": "auto,nonquant_deterministic:on",
        "quant_mode": "none",
        "verbosity": -1,
        "num_threads": 2,
        "seed": 3,
        **extra,
    }


def _scalar_params(device, objective, num_class=1, **extra):
    return {**_params(device, num_class, **extra), "objective": objective, "tree_mode": "scalar"}


def _labels(objective, Y):
    if objective == "multiclass":
        return np.argmax(Y, axis=1)
    if objective in ("multi_quantile", "ordinal_cdf"):
        return Y[:, 0]
    return (Y > 0.7).astype(float) if objective == "multi_label" else Y


def _objective_params(objective):
    extra = {"multi_quantile": {"quantile_alphas": ALPHAS}, "ordinal_cdf": {"ordinal_thresholds": [-0.5, 0.0, 1.5]}}
    return {"objective": objective, **extra.get(objective, {})}


@DEVICES
@MODES
def test_one_active_target_matches_scalar_training(mode, device):
    """A target without gradients adds nothing to the gain, so the trees are those of scalar training."""
    X, Y = _data()
    Y = np.stack([Y[:, 0], np.zeros(len(Y))], axis=1)
    if device == "cpu" and mode.get("bagging_fraction", 1.0) <= 0.5:
        mode = {**mode, "bagging_fraction": 0.55}  # scalar CPU training copies smaller bags, and adds in another order
    # Avoid a 1-ULP SmallNodeSearch vs histogram-subtraction empty-bin tie on seed=3 under uniform-bagging DART.
    mode_p = {**mode, "seed": 4} if (device == "cpu" and mode.get("uniform_drop")) else mode
    vector = lgb.train(_params(device, 2, **mode_p), lgb.Dataset(X, Y), 12)
    scalar = lgb.train(_scalar_params(device, "regression", **mode_p), lgb.Dataset(X, Y[:, 0]), 12)
    prediction = vector.predict(X)
    np.testing.assert_allclose(prediction[:, 0], scalar.predict(X), rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(prediction[:, 1], 0.0)


@DEVICES
@pytest.mark.parametrize(
    "objective", ["multi_regression", "multiclass", "multi_label", "multi_quantile", "ordinal_cdf"]
)
@MODES
def test_scores_kept_during_training_match_the_model(mode, objective, device):
    X, Y = _data()
    y = _labels(objective, Y)
    params = _params(device, 3, **_objective_params(objective), **mode)
    train = lgb.Dataset(X[:1000], y[:1000], free_raw_data=False)
    valid = lgb.Dataset(X[1000:], y[1000:], reference=train, free_raw_data=False)
    booster = lgb.Booster(params, train)
    booster.add_valid(valid, "valid")
    for _ in range(10):
        booster.update()
    booster.rollback_one_iter()
    assert booster.current_iteration() == 9
    assert booster.num_trees() == 9  # one tree per round, whatever the number of targets
    for index, rows in ((0, slice(0, 1000)), (1, slice(1000, None))):
        kept = booster._Booster__inner_predict(data_idx=index)
        np.testing.assert_allclose(kept, booster.predict(X[rows]), rtol=1e-5, atol=1e-5)
    restored = lgb.Booster(model_str=booster.model_to_string())
    np.testing.assert_allclose(restored.predict(X), booster.predict(X), rtol=1e-12)


@DEVICES
def test_forest_leaves_are_the_means_of_their_rows(device):
    X, Y = _data()
    params = _params(device, 3, boosting="rf", feature_fraction=0.5)  # no row bagging: every tree sees every row
    booster = lgb.train(params, lgb.Dataset(X, Y), 6)
    leaves = booster.predict(X, pred_leaf=True)
    trees = [np.stack([Y[leaf == own].mean(axis=0) for own in leaf]) for leaf in leaves.reshape(len(X), -1).T]
    assert len(trees) == 6
    np.testing.assert_allclose(booster.predict(X), np.mean(trees, axis=0), rtol=1e-5, atol=1e-5)


@DEVICES
@pytest.mark.parametrize("objective", ["multi_regression", "multiclass", "multi_quantile"])
def test_forest_keeps_trees_without_a_split(objective, device):
    """A round without a split is still a member of the forest: the leaf of its bag, as in scalar forests."""
    X, Y = _data()
    extra = {**FOREST, "min_data_in_leaf": 5000, "feature_pre_filter": False, "lambda_l2": 3.0}
    quantile = objective == "multi_quantile"
    y = _labels(objective, Y)
    params = _params(device, 3, **_objective_params(objective), **extra)
    booster = lgb.train(params, lgb.Dataset(X, y), 8)
    assert [tree["num_leaves"] for tree in booster.dump_model()["tree_info"]] == [1] * 8

    def rounds(model):
        return np.vstack([model.predict(X[:1], start_iteration=i, num_iteration=1).reshape(1, -1) for i in range(8)])

    outputs = rounds(booster)
    assert np.all(np.ptp(outputs, axis=0) > 1e-4)  # every round has its own bag
    if objective == "multiclass":
        np.testing.assert_allclose(outputs, np.tile(np.bincount(y) / len(y), (8, 1)), atol=0.05)  # class shares
    else:
        scalar = [
            lgb.train(
                _scalar_params(device, "quantile" if quantile else "regression", alpha=ALPHAS[k], **extra),
                lgb.Dataset(X, y if quantile else Y[:, k]),
                8,
            )
            for k in range(3)
        ]
        np.testing.assert_allclose(outputs, np.hstack([rounds(model) for model in scalar]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(booster.predict(X), np.tile(outputs.mean(axis=0), (len(X), 1)), rtol=1e-6, atol=1e-6)


@DEVICES
def test_empty_bags_of_a_forest_use_no_feature_sample(device):
    """A node's feature draw depends on the number of trees trained before; both devices leave out empty bags."""
    rng = np.random.default_rng(0)
    X = rng.permuted(np.tile(np.arange(12.0), (6, 1)).T, axis=0)
    Y = rng.normal(size=(12, 2)) * 10
    params = _params(device, 2, boosting="rf", bagging_freq=1, bagging_fraction=0.12, feature_fraction_bynode=0.17)
    params.update(num_leaves=2, min_data_in_leaf=1, min_sum_hessian_in_leaf=0, feature_fraction_seed=2)
    booster = lgb.train(params, lgb.Dataset(X, Y, params={"min_data_in_bin": 1}), 60)
    trained = 0
    found, expected = [], []
    for i, tree in enumerate(booster.dump_model()["tree_info"]):
        output = booster.predict(X[:1], start_iteration=i, num_iteration=1)[0]
        if tree["num_leaves"] == 1 and np.allclose(output, Y.mean(axis=0), atol=1e-4):
            continue  # no row in the bag: the averages, without a call of the learner
        if tree["num_leaves"] == 2:
            found.append(tree["tree_structure"]["split_feature"])
            expected.extend(_node_features(2, _root_key(trained), 6, 0.17))  # one feature of six
        trained += 1
    assert trained < 58
    assert len(found) > 10
    assert found == expected


@DEVICES
@pytest.mark.parametrize("limit", [{"lambda_l2": 20.0}, {"max_delta_step": 0.5}, {"lambda_l1": 30.0}], ids=str)
def test_forest_starts_from_the_averages(limit, device):
    """Independent trees cannot make up for a start at zero, so a shift of the targets only shifts the forest."""
    X, Y = _data()
    shift = np.array([20.0, -30.0, 5.0])
    params = _params(device, 3, **FOREST, **limit)
    centered = lgb.train(params, lgb.Dataset(X, Y), 20).predict(X)
    shifted = lgb.train(params, lgb.Dataset(X, Y + shift), 20).predict(X)
    np.testing.assert_allclose(shifted - shift, centered, atol=0.02 * Y.std())
    copied = lgb.train(params, lgb.Dataset(X, np.tile(Y[:, :1] + 20.0, 3)), 20).predict(X)
    scalar_params = _scalar_params(device, "regression", **FOREST, **limit)
    scalar = lgb.train(scalar_params, lgb.Dataset(X, Y[:, 0] + 20.0), 20).predict(X)
    # not equal: scalar CPU trees stop searching a feature below a node where it had no gain
    assert np.mean(np.abs(copied - scalar[:, None])) < 0.01 * Y[:, 0].std()


@DEVICES
@pytest.mark.parametrize("limit", [{}, {"lambda_l1": 0.5}, {"max_delta_step": 5.0}], ids=str)
def test_automatic_sketch_lets_every_target_shape_a_forest(limit, device):
    """A forest's gradients do not change between trees, so top_k would pick the same targets for each of them."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 20))
    Y = X * (1 + 0.02 * np.arange(20))  # target k depends on feature k alone
    params = _params(device, 20, sketch_outputs=4, num_leaves=31, **FOREST, **limit)
    booster = lgb.train(params, lgb.Dataset(X, Y), 60)
    assert np.count_nonzero(booster.feature_importance("split") >= 10) >= 18  # top_k: 6
    if limit:
        chosen = lgb.train({**params, "sketch_method": "random_sample"}, lgb.Dataset(X, Y), 60)
        np.testing.assert_array_equal(booster.predict(X), chosen.predict(X))


def test_top_k_sketch_of_a_forest_warns(capfd):
    X, Y = _data(300, num_targets=6)
    params = {**_params("cpu", 6, sketch_method="top_k", sketch_outputs=2, **FOREST), "verbosity": 0}
    lgb.train(params, lgb.Dataset(X, Y), 1)
    captured = capfd.readouterr()
    assert "sketch_method=top_k with boosting=rf" in captured.out + captured.err


@DEVICES
@MODES
def test_the_other_tree_options_work_with_the_mode(mode, device):
    X, Y = _data()
    X[:, 7] = np.random.default_rng(1).integers(0, 12, len(X))
    params = _params(device, 3, lambda_l1=0.5, path_smooth=2.0, feature_fraction_bynode=0.7, **mode)
    booster = lgb.train(params, lgb.Dataset(X, Y, categorical_feature=[7]), 15)
    assert np.mean((booster.predict(X) - Y) ** 2) < 0.8 * np.mean((Y - Y.mean(axis=0)) ** 2)


@pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="requires CUDA-enabled Falcata build (set TASK=cuda)")
@pytest.mark.parametrize("objective", ["multi_regression", "multiclass", "multi_label", "ordinal_cdf"])
@pytest.mark.parametrize("mode", [DART, {"boosting": "rf", "feature_fraction": 0.6}], ids=["dart", "rf"])
def test_cuda_matches_the_cpu(mode, objective):
    """Without row bagging: the two devices draw different bags."""
    X, Y = _data()
    y = _labels(objective, Y)
    cpu, cuda = (
        lgb.train(_params(device, 3, **_objective_params(objective), **mode), lgb.Dataset(X, y), 10).predict(X)
        for device in ("cpu", "cuda")
    )
    np.testing.assert_allclose(cuda, cpu, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("boosting", ["dart", "rf"])
def test_multi_gpu_is_refused(boosting):
    X, Y = _data(200)
    params = _params("cuda", 3, **{**(DART if boosting == "dart" else FOREST), "num_gpu": 2})
    with pytest.raises(lgb.basic.FalcataError, match="num_gpu=1"):
        lgb.train(params, lgb.Dataset(X, Y), 1)
