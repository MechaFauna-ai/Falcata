"""Inputs that were accepted and gave wrong predictions without an error."""

import pickle

import numpy as np
import pytest

import falcata as flc
from falcata.irf import IterativeRandomForest
from falcata.multilabel import FalcataClassifierChain, MultiOutputFalcataClassifier

pd = pytest.importorskip("pandas")

PARAMS = {"num_threads": 2, "verbosity": -1}


@pytest.mark.parametrize("labels", [(1, 2), (-1, 1), (0, 2)])
@pytest.mark.parametrize(
    "fit",
    [
        lambda X, Y: flc.fit_many(X, Y, tasks=["regression", "binary"], n_estimators=3, device="cpu"),
        MultiOutputFalcataClassifier(n_estimators=3, device="cpu").fit,
        FalcataClassifierChain(n_estimators=3, device="cpu").fit,
        lambda X, Y: IterativeRandomForest(n_estimators=3, n_bootstrap=2, device="cpu").fit(X, Y[:, 1]),
    ],
    ids=["fit_many", "multi_output", "chain", "irf"],
)
def test_binary_labels_other_than_0_and_1_are_refused(fit, labels):
    X = np.random.default_rng(0).normal(size=(200, 3))
    Y = np.column_stack([X[:, 1] > 0, np.where(X[:, 0] > 0, labels[1], labels[0])])
    with pytest.raises(flc.basic.FalcataError, match="Binary labels must be 0 or 1"):
        fit(X, Y)


@pytest.mark.parametrize("per_target", [False, True])
def test_labels_of_excluded_rows_are_not_checked(per_target):
    X = np.random.default_rng(0).normal(size=(200, 3))
    y = (X[:, 0] > 0).astype(float)
    y[:20], y[20:40] = -1.0, np.nan
    weights = np.ones((200, 1) if per_target else 200)
    weights[:20] = 0.0
    result = flc.fit_many(X, y, tasks="binary", row_weights=weights, n_estimators=3, keep_models=True, device="cpu")
    assert result is not None


def test_fit_many_takes_any_label_for_regression():
    X = np.random.default_rng(0).normal(size=(200, 3))
    flc.fit_many(X, np.column_stack([X[:, 0] * 5, X[:, 0] > 0]), tasks=["regression", "binary"], n_estimators=3)


@pytest.mark.parametrize("members", [{}, {"rff_kernel": True}])
def test_diverse_ensemble_predict_does_not_depend_on_the_column_order(members):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(800, 6)), columns=list("abcdef"))
    y = 2 * X["a"] + X["b"] - X["c"] * X["d"] + 0.3 * rng.normal(size=800)
    ensemble = flc.DiverseEnsemble(
        task="regression", preset="fast", nfold=3, num_boost_round=20, device_type="cpu", base_params=PARAMS, **members
    ).fit(X, y)
    want = ensemble.predict(X)
    np.testing.assert_array_equal(ensemble.predict(X[list("fedcba")]), want)
    # without names, columns are read by position
    np.testing.assert_allclose(ensemble.predict(X.to_numpy()), want, rtol=1e-6)


def test_transformed_features_and_shap_values_do_not_depend_on_the_column_order():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=600), "b": rng.normal(size=600)})
    X["k"] = pd.Categorical(rng.choice(list("pqrs"), size=600))
    y = X["a"] + (X["k"] == "p")
    options = {"task": "regression", "preset": "fast", "nfold": 3, "num_boost_round": 10, "device_type": "cpu"}
    ensemble = flc.DiverseEnsemble(cat_ctr=True, base_params=PARAMS, **options).fit(X, y)
    pd.testing.assert_frame_equal(ensemble.transform_features(X[["k", "b", "a"]]), ensemble.transform_features(X))
    pytest.importorskip("shap")
    ensemble = flc.DiverseEnsemble(base_params=PARAMS, **options).fit(X[["a", "b"]], X["a"])
    explanation = ensemble.shap_explanation(X[["b", "a"]])
    total = explanation.values.sum(axis=1) + explanation.base_values
    np.testing.assert_allclose(total, ensemble.predict(X[["a", "b"]]), rtol=1e-5, atol=1e-5)
    with pytest.raises(flc.basic.FalcataError, match="Expected .a. at position 0"):
        ensemble.shap_explanation(X[["b", "a"]], validate_features=True)
    np.testing.assert_array_equal(explanation.data, X[list(explanation.feature_names)].to_numpy())


@pytest.mark.parametrize("dtype", ["category", "object"])
def test_booster_of_an_ensemble_with_a_date_column(dtype):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 2)), columns=["a", "b"])
    X["day"] = pd.Series(pd.date_range("2020-01-01", periods=600, freq="7h").strftime("%Y-%m-%d")).astype(dtype)
    y = X["a"] + 0.01 * np.arange(600)
    ensemble = flc.DiverseEnsemble(
        task="regression", preset="fast", nfold=3, num_boost_round=10, device_type="cpu", base_params=PARAMS
    ).fit(X, y)
    assert ensemble.datetime_cols_parsed_ == ["day"]
    with pytest.warns(UserWarning, match=r"expand_datetimes\(X\)"):
        booster = ensemble.to_booster()
    np.testing.assert_allclose(booster.predict(ensemble.expand_datetimes(X)), ensemble.predict(X), rtol=1e-6)


CATEGORIES = {
    "strings": ["ant", "bee", "cat", "dog"],
    "integers": [3, 5, 8, 9],
    "timestamps": list(pd.date_range("2024-01-01", periods=4)),
    "dates": list(pd.date_range("2024-01-01", periods=4).date),
    "intervals": list(pd.interval_range(0, 4)),
    "time zone": list(pd.interval_range(pd.Timestamp("2024-03-29", tz="Europe/Zurich"), periods=4)),
    "tuples": [("x", 1), ("x", 2), ("y", 1), ("y", 2)],
}


@pytest.mark.parametrize("kind", CATEGORIES)
@pytest.mark.parametrize("pool_type", ["CatCTRPool", "FeaturePool"])
def test_saved_pools_keep_the_pandas_categories(pool_type, kind, tmp_path):
    values = CATEGORIES[kind]
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 4, size=1000)
    y = codes * 10.0
    X = pd.DataFrame(
        {"k": pd.Categorical([values[c] for c in codes], categories=values), "x": rng.normal(size=1000) + y}
    )
    pool = (
        flc.CatCTRPool(max_order=1, priors=(1.0,))
        if pool_type == "CatCTRPool"
        else flc.FeaturePool(min_interaction_gain=0.0)
    )
    pool.fit_transform(X, y)
    pool.save(tmp_path / "pool.txt")
    # a test set without the first category numbers the others differently
    test = pd.DataFrame({"k": pd.Categorical([values[1], values[3], values[2]], categories=values[1:]), "x": [0.0] * 3})
    want = pool.transform(test, copy_orig=False).to_numpy()
    for restored in (type(pool).load(tmp_path / "pool.txt"), pickle.loads(pickle.dumps(pool))):
        np.testing.assert_array_equal(restored.transform(test, copy_orig=False).to_numpy(), want)


def test_a_pool_with_unusual_categories_can_be_pickled_but_not_saved_as_text():
    codes = np.random.default_rng(0).integers(0, 4, size=400)
    X = pd.DataFrame({"k": pd.Categorical(pd.to_timedelta(codes, unit="D")), "x": np.arange(400.0)})
    pool = flc.CatCTRPool(max_order=1, priors=(1.0,))
    pool.fit_transform(X, codes.astype(float))
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(pool)).transform(X, copy_orig=False).to_numpy(),
        pool.transform(X, copy_orig=False).to_numpy(),
    )
    with pytest.raises(TypeError, match="Timedelta"):
        pool.to_string()
