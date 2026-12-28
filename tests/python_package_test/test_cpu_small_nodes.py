"""CPU nodes with fewer rows than bins are searched from their rows; the models must equal the histogram path's."""

import re

import numpy as np
import pytest
from scipy import sparse

import falcata as flc

# A split penalty too small to change any gain in double precision, but enough to keep training on the histogram path.
HISTOGRAM_PATH = {"cegb_penalty_split": 1e-300}


def _trees(X, y, params, weight=None, categorical=None, rounds=5, **kwargs):
    params = {"device_type": "cpu", "verbose": -1, "metric": "none", "num_threads": 1, **params}
    if "force_row_wise" not in params:
        # by default the histogram layout is timed, and models of two layouts can differ in the last digits
        params["force_col_wise"] = True
    data = flc.Dataset(X, label=y, weight=weight, params=params, categorical_feature=categorical or "auto")
    model = flc.train(params, data, rounds, **kwargs)
    return model.model_to_string().split("\nparameters:", 1)[0], model


def _assert_same_as_histograms(X, y, params, **kwargs):
    actual, model = _trees(X, y, params, **kwargs)
    expected, _ = _trees(X, y, {**params, **HISTOGRAM_PATH}, **kwargs)
    assert actual == expected
    return model


def _leaves_searched_from_rows(capsys, X, y, params, **kwargs):
    capsys.readouterr()
    _trees(X, y, {**params, "verbose": 2}, **kwargs)
    log = capsys.readouterr().out
    assert "Trained a tree" in log  # debug lines are captured
    return sum(int(count) for count in re.findall(r"Searched (\d+) leaves from their rows", log))


FOREST = {
    "boosting": "rf",
    "bagging_fraction": 0.632,
    "bagging_freq": 1,
    "feature_fraction_bynode": 0.07,
    "num_leaves": 1024,
    "min_data_in_leaf": 1,
    "min_sum_hessian_in_leaf": 0,
}


@pytest.mark.parametrize("num_threads", [1, 4])
# 0.4 with fewer than 100 features trains on a copied subset, refilled for every tree
@pytest.mark.parametrize(("bagging_fraction", "num_features"), [(0.632, 200), (0.4, 40)])
def test_deep_forest_matches_histogram_path(capsys, num_threads, bagging_fraction, num_features):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(800, num_features))
    y = X[:, :5].sum(axis=1) + rng.normal(size=800)
    params = {**FOREST, "objective": "regression", "num_threads": num_threads, "bagging_fraction": bagging_fraction}
    model = _assert_same_as_histograms(X, y, params)
    num_leaves = sum(tree["num_leaves"] for tree in model.dump_model()["tree_info"])
    assert num_leaves > 5 * 200
    # a tree with n leaves searches up to 2 n - 1 nodes; most of them are small
    assert _leaves_searched_from_rows(capsys, X, y, params) > num_leaves
    assert _leaves_searched_from_rows(capsys, X, y, {**params, **HISTOGRAM_PATH}) == 0


def test_inexact_gradient_sums_fall_back(capsys):
    # 1e-12 next to values around 1 makes sums depend on their order, so the histogram path must keep the tree
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 20))
    y = X[:, 0] + rng.normal(size=600)
    y[::7] = 1e-12 * rng.normal(size=y[::7].size)
    params = {**FOREST, "objective": "regression", "feature_fraction_bynode": 0.3, "boost_from_average": False}
    _assert_same_as_histograms(X, y, params)
    assert _leaves_searched_from_rows(capsys, X, y, params) == 0


def test_wide_data_builds_sampled_features_only(capsys):
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 1500))
    y = X[:, 0] + rng.normal(size=300)
    params = {"objective": "regression", "feature_fraction_bynode": 0.02, "wide_bynode_histograms": True}
    params = {**FOREST, **params, "num_leaves": 200}
    model = _assert_same_as_histograms(X, y, params)
    num_leaves = sum(tree["num_leaves"] for tree in model.dump_model()["tree_info"])
    assert _leaves_searched_from_rows(capsys, X, y, params) > num_leaves


def test_random_categorical_search_keeps_its_draws():
    rng = np.random.default_rng(4)
    X = rng.integers(0, 10, size=(600, 6)).astype(float)
    y = (X[:, 0] % 3) + rng.normal(size=600)
    params = {"objective": "regression", "cat_random_search": 2, "feature_fraction_bynode": 0.5, "min_data_in_leaf": 2}
    _assert_same_as_histograms(X, y, params, categorical=list(range(6)))


def test_negative_feature_contri():
    X = np.column_stack([np.arange(6), [0, 1, 0, 1, 0, 1]]).astype(float)
    y = np.array([10.0, 10, 0, 2, 0, 1])
    params = {"objective": "regression", "feature_contri": [1, -1], "min_data_in_leaf": 2, "min_data_in_bin": 1}
    _assert_same_as_histograms(X, y, {**params, "num_leaves": 3, "min_sum_hessian_in_leaf": 0})


def test_deep_chain_with_rarely_sampled_features():
    # a feature first sampled far down a branch is replayed for all its ancestors
    X = np.column_stack([np.arange(1100), np.random.default_rng(6).normal(size=(1100, 3))])
    y = np.round(1.015 ** np.arange(1100.0))  # integers below 2^24, so the sums are exact
    params = {"objective": "regression", "num_leaves": 1000, "min_data_in_leaf": 1, "min_sum_hessian_in_leaf": 0}
    params.update(max_bin=5000, min_data_in_bin=1, split_select_weights=[1, 0.01, 0.01, 0.01])
    params.update(feature_fraction_bynode=0.3, boost_from_average=False)
    model = _assert_same_as_histograms(X, y, params, rounds=1)
    assert model.trees_to_dataframe()["node_depth"].max() > 15


def test_new_training_data_with_another_most_frequent_bin():
    X = (np.arange(450) % 30).astype(float)[:, None]
    other = X.copy()
    other[112:] = 15.0
    y = np.random.default_rng(155).normal(size=450)

    def run(extra):
        params = {"objective": "regression", "num_leaves": 6, "min_data_in_leaf": 1, "min_sum_hessian_in_leaf": 0}
        params.update(device_type="cpu", verbose=-1, num_threads=1, force_col_wise=True, **extra)
        booster = flc.Booster(params, flc.Dataset(X, label=y, params=params))
        booster.update()
        booster.update(train_set=flc.Dataset(other, label=y, params=params))
        return booster.model_to_string().split("\nparameters:", 1)[0]

    assert run({}) == run(HISTOGRAM_PATH)


def test_stochastic_quantization():
    # stochastic rounding gives rows different hessians although the objective's is constant
    rng = np.random.default_rng(14)
    X = rng.normal(size=(300, 4))
    y = X[:, 0] + rng.normal(size=300)
    for seed in range(8):
        params = {"objective": "regression", "force_row_wise": True, "quant_mode": "stochastic", "seed": seed}
        _assert_same_as_histograms(X, y, {**params, "min_data_in_leaf": 2})


def test_custom_node_sampling_with_feature_fraction():
    rng = np.random.default_rng(5)
    X = rng.poisson(0.1, size=(50, 10)).astype(float)
    y = X.sum(axis=1) + rng.normal(size=50)
    params = {"objective": "regression", "force_col_wise": True, "min_data_in_leaf": 1, "feature_fraction": 0.1}
    params.update(feature_fraction_bynode=0.4, split_select_weights=[1.0] * 10, min_sum_hessian_in_leaf=0)
    _assert_same_as_histograms(sparse.csr_matrix(X), y, params)


def test_custom_node_sampling_small_nodes_sub_tree_sample(capsys):
    # Verify the small-node row path runs and matches histograms bitwise when custom node
    # sampling draws a strict subset of a tree's feature_fraction sample (30 features -> 9/tree -> 4/node).
    rng = np.random.default_rng(19)
    X = np.where(rng.random((120, 30)) < 0.2, rng.normal(size=(120, 30)), 0.0)
    y = np.round(10.0 * (3.0 * X[:, 0] - 2.0 * X[:, 1] + X[:, 2]))
    base = {
        "objective": "regression",
        "force_col_wise": True,
        "num_leaves": 31,
        "min_data_in_leaf": 2,
        "min_sum_hessian_in_leaf": 0,
        "boost_from_average": False,
        "feature_fraction": 0.3,
        "feature_fraction_bynode": 0.4,
    }
    for custom in [
        {"split_select_weights": [1.0] * 30},
        {"always_split_variables": [0]},
        {"feature_groups": [0] * 15 + [1] * 15, "feature_group_weights": [2.0, 1.0]},
    ]:
        p = {**base, **custom}
        _assert_same_as_histograms(sparse.csr_matrix(X), y, p, rounds=4)
        assert _leaves_searched_from_rows(capsys, sparse.csr_matrix(X), y, p, rounds=4) > 0
        assert _leaves_searched_from_rows(capsys, sparse.csr_matrix(X), y, {**p, **HISTOGRAM_PATH}, rounds=4) == 0


@pytest.mark.parametrize("seed", range(10))
def test_zero_as_missing_with_a_frequent_nonzero_value(seed):
    # the most frequent bin is not the zero bin: the sums of a left-to-right split then miss that bin's rows
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(200, 4))
    X[rng.random(X.shape) < 0.75] = -5.0
    X[rng.random(200) < 0.75, 1] = 3.0
    X[rng.random(X.shape) < 0.1] = 0.0
    y = X[:, 0] + X[:, 1] + rng.normal(size=200)
    params = {"objective": "regression", "zero_as_missing": True, "min_data_in_leaf": 1, "num_leaves": 60}
    _assert_same_as_histograms(X, y, params)


def test_reset_parameter_and_new_training_data():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 30))
    y = X[:, 0] + rng.normal(size=500)

    def run(extra):
        params = {"objective": "regression", "num_leaves": 31, "min_data_in_leaf": 2, "verbose": -1, "num_threads": 1}
        params.update(device_type="cpu", **extra)
        data = flc.Dataset(X, label=y, params=params, free_raw_data=False).construct()
        other = flc.Dataset(X[::-1] * 0.5, label=y[::-1], reference=data, params=params).construct()
        booster = flc.Booster(params, data)
        booster.update()
        booster.reset_parameter({"num_leaves": 200})
        booster.update()
        booster.update(train_set=other)
        booster.update()
        return booster.model_to_string().split("\nparameters:", 1)[0]

    assert run({}) == run(HISTOGRAM_PATH)


@pytest.mark.parametrize("seed", range(60))
def test_random_configurations_match_histogram_path(seed):
    rng = np.random.default_rng(seed)

    def pick(*options):
        return options[rng.integers(len(options))]

    n, num_features = pick(40, 300, 800, 3000), pick(2, 15, 60)
    X = rng.normal(size=(n, num_features))
    X[:, ::2] = rng.poisson(pick(0.2, 2.0), size=X[:, ::2].shape)
    if rng.random() < 0.4:
        X[rng.random(X.shape) < pick(0.05, 0.5)] = np.nan
    categorical = [1] if rng.random() < 0.3 else None
    if categorical:
        X[:, 1] = rng.integers(0, 20, n)
    signal = np.nan_to_num(X[:, 0]) + rng.normal(size=n)
    objective = pick("regression", "binary", "multiclass", "poisson", "regression_l1")
    y = signal
    params = {"objective": objective}
    if objective == "binary":
        y = (signal > np.median(signal)).astype(float)
    elif objective == "multiclass":
        params["num_class"] = 3
        y = np.digitize(signal, np.quantile(signal, [0.3, 0.6])).astype(float)
    elif objective == "poisson":
        y = rng.poisson(np.exp(np.clip(signal / 4, -2, 2))).astype(float)
    params.update(
        boosting=pick("gbdt", "gbdt", "rf"),
        num_leaves=int(pick(7, 63, 500)),
        min_data_in_leaf=int(pick(1, 1, 3, 20)),
        min_sum_hessian_in_leaf=pick(0.0, 1e-3, 1.0),
        max_bin=int(pick(15, 255, 500)),
        feature_fraction_bynode=pick(1.0, 0.1, 0.5),
        feature_fraction=pick(1.0, 0.6),
        lambda_l1=pick(0.0, 0.3),
        lambda_l2=pick(0.0, 1.0),
        max_delta_step=pick(0.0, 0.0, 0.5),
        path_smooth=pick(0.0, 0.0, 2.0),
        min_gain_to_split=pick(0.0, 0.05),
        zero_as_missing=bool(rng.random() < 0.2),
        num_threads=int(pick(1, 4)),
        seed=seed,
    )
    if params["boosting"] == "rf" or rng.random() < 0.4:
        params.update(bagging_fraction=pick(0.4, 0.7), bagging_freq=1)
    weight = rng.uniform(0.1, 3.0, n) if rng.random() < 0.3 else None
    data = sparse.csr_matrix(X) if categorical is None and rng.random() < 0.3 else X
    _assert_same_as_histograms(data, y, params, weight=weight, categorical=categorical)


def test_growing_num_leaves_again_keeps_extra_trees():
    # histogram pool entries that num_leaves=2 left unused kept the search without extra_trees
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 8))
    y = X[:, 0] + rng.normal(size=2000)
    params = {"objective": "regression", "device_type": "cpu", "verbose": -1, "num_threads": 1, "num_leaves": 31}
    params.update(force_col_wise=True, boost_from_average=False)

    def structure(tree):
        return [line for line in tree.split("\n") if line.startswith(("split_feature=", "threshold="))]

    booster = flc.Booster(params, flc.Dataset(X, label=y, params=params))
    booster.update()
    init_score = booster.predict(X, raw_score=True)
    booster.reset_parameter({"num_leaves": 2, "extra_trees": True})
    booster.update()
    booster.reset_parameter({"num_leaves": 31})
    booster.update()

    params.update(num_leaves=2, extra_trees=True)
    fresh = flc.Booster(params, flc.Dataset(X, label=y, init_score=init_score, params=params))
    fresh.update()
    fresh.reset_parameter({"num_leaves": 31})
    fresh.update()

    actual, expected = (b.model_to_string().split("Tree=")[1:] for b in (booster, fresh))
    assert [structure(tree) for tree in actual[1:]] == [structure(tree) for tree in expected]
