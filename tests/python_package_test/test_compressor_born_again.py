# coding: utf-8
"""Tests for Born-Again Tree Ensembles lossless compression (Vidal & Schiffer, ICML 2020)."""

import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_classification, make_regression
from sklearn.model_selection import train_test_split

import falcata as flc
from falcata.compressor import BornAgainModel, CompressedModel, available_compressors


def test_born_again_registered() -> None:
    assert "born-again" in available_compressors()
    assert "born-again" in flc.available_compressors()


@pytest.mark.parametrize("objective", ["depth_leaves", "leaves_depth", "heuristic"])
def test_born_again_binary_exact_sign_agreement(objective: str) -> None:
    rng = np.random.default_rng(42)
    X, y = make_classification(
        n_samples=300,
        n_features=4,
        n_informative=4,
        n_redundant=0,
        random_state=42,
    )
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.3, random_state=42)

    dtrain = flc.Dataset(X_tr, label=y_tr)
    bst = flc.train(
        {
            "objective": "binary",
            "max_depth": 2,
            "num_leaves": 4,
            "learning_rate": 0.3,
            "min_data_in_leaf": 10,
            "verbosity": -1,
            "seed": 42,
        },
        dtrain,
        num_boost_round=5,
    )

    compressed = bst.compress("born-again", mode="sign", objective=objective)
    assert isinstance(compressed, BornAgainModel)
    assert compressed.num_trees() == 1
    assert compressed.to_booster().num_trees() == 1
    assert compressed.stats.original_num_trees == 5
    assert compressed.stats.extra["compressed_num_trees"] == 1
    assert compressed.stats.extra["lossless"] is True
    if objective != "heuristic":
        assert compressed.stats.extra["exact_optimal"] is True

    # Test on train, test, AND wide random samples across the entire feature space.
    X_probe = np.vstack([X_tr, X_te, rng.uniform(-5.0, 5.0, size=(2000, X.shape[1])).astype(np.float32)])
    orig_raw = bst.predict(X_probe, raw_score=True)
    comp_raw = compressed.predict(X_probe, raw_score=True)
    np.testing.assert_array_equal(orig_raw > 0.0, comp_raw > 0.0)

    orig_prob = bst.predict(X_probe)
    comp_prob = compressed.predict(X_probe)
    np.testing.assert_array_equal(orig_prob > 0.5, comp_prob > 0.5)


def test_born_again_regression_exact_values() -> None:
    rng = np.random.default_rng(7)
    X, y = make_regression(n_samples=250, n_features=3, n_informative=3, noise=1.0, random_state=7)
    X = X.astype(np.float32)
    y = y.astype(np.float32)

    dtrain = flc.Dataset(X, label=y)
    bst = flc.train(
        {
            "objective": "regression",
            "max_depth": 2,
            "num_leaves": 3,
            "learning_rate": 0.4,
            "min_data_in_leaf": 15,
            "verbosity": -1,
            "seed": 7,
        },
        dtrain,
        num_boost_round=4,
    )

    compressed = flc.compress(bst, "born-again", mode="exact", objective="depth_leaves", tolerance=1e-9)
    assert isinstance(compressed, BornAgainModel)
    assert compressed.to_booster().num_trees() == 1
    assert compressed.stats.extra["exact_optimal"] is True

    X_probe = np.vstack([X, rng.uniform(-4.0, 4.0, size=(2000, X.shape[1])).astype(np.float32)])
    np.testing.assert_allclose(compressed.predict(X_probe), bst.predict(X_probe), rtol=1e-7, atol=1e-7)


def test_born_again_random_forest_average_output() -> None:
    X, y = load_breast_cancer(return_X_y=True)
    X = X[:, :5].astype(np.float32)
    y = y.astype(np.float32)

    dtrain = flc.Dataset(X, label=y)
    rf = flc.train(
        {
            "boosting": "rf",
            "objective": "binary",
            "max_depth": 2,
            "num_leaves": 4,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "min_data_in_leaf": 10,
            "verbosity": -1,
            "seed": 11,
        },
        dtrain,
        num_boost_round=5,
    )

    comp_sign = rf.compress("born-again", mode="sign", objective="depth_leaves")
    assert comp_sign.to_booster().num_trees() == 1
    np.testing.assert_array_equal(comp_sign.predict(X, raw_score=True) > 0.0, rf.predict(X, raw_score=True) > 0.0)

    comp_exact = rf.compress("born-again", mode="exact", objective="heuristic")
    np.testing.assert_allclose(comp_exact.predict(X), rf.predict(X), rtol=1e-7, atol=1e-7)


def test_train_with_compression_arg_and_none() -> None:
    X, y = make_classification(n_samples=200, n_features=4, n_informative=3, n_redundant=0, random_state=3)
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    dtrain = flc.Dataset(X, label=y)
    params = {
        "objective": "binary",
        "max_depth": 2,
        "num_leaves": 4,
        "learning_rate": 0.25,
        "min_data_in_leaf": 10,
        "verbosity": -1,
        "seed": 3,
    }

    bst_none = flc.train(params, dtrain, num_boost_round=4, compression=None)
    assert isinstance(bst_none, flc.Booster)
    assert bst_none.num_trees() == 4

    comp = flc.train(
        params,
        dtrain,
        num_boost_round=4,
        compression="born-again",
        compression_kwargs={"mode": "sign", "objective": "depth_leaves"},
    )
    assert isinstance(comp, CompressedModel)
    assert comp.to_booster().num_trees() == 1
    np.testing.assert_array_equal(comp.predict(X) > 0.5, bst_none.predict(X) > 0.5)


def test_diverse_ensemble_compression_and_direct_compress() -> None:
    X, y = load_breast_cancer(return_X_y=True)
    X = X[:, :6].astype(np.float32)
    y = y.astype(np.float32)
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.25, random_state=42)

    specs = [
        flc.ModelSpec(
            name="gbdt_tiny",
            params={"boosting": "gbdt", "max_depth": 2, "num_leaves": 3, "learning_rate": 0.3, "min_data_in_leaf": 15},
            num_boost_round=3,
            early_stopping_rounds=0,
        ),
        flc.ModelSpec(
            name="rf_tiny",
            params={
                "boosting": "rf",
                "max_depth": 2,
                "num_leaves": 4,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "feature_fraction": 0.8,
                "min_data_in_leaf": 15,
            },
            num_boost_round=3,
            early_stopping_rounds=0,
        ),
    ]

    ens_plain = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        nfold=2,
        selector="nn_logistic",
        include_oblique=False,
        device_type="cpu",
        seed=42,
    ).fit(X_tr, y_tr)

    ens_comp = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        nfold=2,
        selector="nn_logistic",
        include_oblique=False,
        device_type="cpu",
        seed=42,
        compression="born-again",
        compression_kwargs={"mode": "sign", "objective": "heuristic"},
    ).fit(X_tr, y_tr)

    assert ens_comp.compressed_model_ is not None
    assert ens_comp.compressed_model_.to_booster().num_trees() == 1
    np.testing.assert_array_equal(ens_comp.predict(X_te) > 0.5, ens_plain.predict(X_te) > 0.5)

    direct = ens_plain.compress("born-again", mode="sign", objective="heuristic")
    np.testing.assert_array_equal(direct.predict(X_te) > 0.5, ens_plain.predict(X_te) > 0.5)


def test_sklearn_compression_and_roundtrip(tmp_path: Path) -> None:
    X, y = make_classification(n_samples=200, n_features=4, n_informative=4, n_redundant=0, random_state=5)
    X = X.astype(np.float32)

    clf = flc.FalcataClassifier(
        max_depth=2,
        num_leaves=4,
        n_estimators=4,
        learning_rate=0.3,
        min_child_samples=10,
        verbosity=-1,
        random_state=5,
        compression="born-again",
        compression_kwargs={"mode": "sign", "objective": "depth_leaves"},
    )
    clf.fit(X, y)
    assert clf._compressed_model is not None
    assert clf._compressed_model.to_booster().num_trees() == 1

    # Compare against uncompressed booster inside clf
    np.testing.assert_array_equal(clf.predict(X), (clf.booster_.predict(X) > 0.5).astype(int))

    # Interpretability + save/load roundtrip
    df = clf._compressed_model.trees_to_dataframe()
    assert len(df) == clf._compressed_model.stats.extra["compressed_num_nodes"]
    model_path = tmp_path / "born_again.txt"
    clf._compressed_model.save(model_path)
    reloaded = BornAgainModel.load(model_path)
    np.testing.assert_allclose(reloaded.predict(X), clf._compressed_model.predict(X), rtol=1e-12, atol=1e-12)


def test_unknown_compression_method_raises() -> None:
    X, y = make_regression(n_samples=60, n_features=3, random_state=0)
    bst = flc.train({"objective": "regression", "verbosity": -1}, flc.Dataset(X, label=y), num_boost_round=2)
    with pytest.raises(flc.basic.FalcataError, match="Unknown compression method"):
        bst.compress("not-a-real-compressor")


def test_born_again_warns_when_max_leaves_makes_the_tree_wrong() -> None:
    X = np.random.default_rng(3).normal(size=(1000, 4))
    y = X[:, 0] + np.sin(3 * X[:, 1]) + X[:, 2] * X[:, 3]
    bst = flc.train({"objective": "regression", "num_leaves": 7, "verbosity": -1}, flc.Dataset(X, y), 5)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        exact = bst.compress("born-again")
    assert exact.stats.extra["lossless"] is True
    np.testing.assert_allclose(exact.predict(X), bst.predict(X), atol=1e-6)

    with pytest.warns(UserWarning, match="is not exact"):
        capped = bst.compress("born-again", max_leaves=8)
    assert capped.stats.extra["lossless"] is False


def test_auto_compression_does_not_use_an_inexact_born_again_tree() -> None:
    """The auto compressor returned the wrong tree without a word when born-again reached its limit of leaves."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 12))
    y = X @ rng.normal(size=12) + np.sin(3 * X[:, 0]) * X[:, 1]
    bst = flc.train({"num_leaves": 31, "max_depth": 6, "verbosity": -1}, flc.Dataset(X, y), 10)
    compressed = flc.compress(bst, "auto", goal="interpretability")
    np.testing.assert_allclose(compressed.predict(X), bst.predict(X), atol=1e-6)
    assert "no exact single tree" in compressed.plan["reason"]


def test_auto_compression_does_not_choose_add_for_a_model_with_pools() -> None:
    """ADD sees only the trees, so predicting raw rows failed for want of the pool's columns."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 4))
    y = (X[:, 0] - X[:, 1] > 0).astype(float)
    pool = flc.FeaturePool(max_interactions=4, max_groupby_pairs=0, min_interaction_gain=0.0, max_freq_cols=0)
    X_pool = pool.fit_transform(X, y, numeric_cols=[0, 1, 2, 3], categorical_cols=[])
    bst = flc.train({"objective": "binary", "num_leaves": 2, "verbosity": -1}, flc.Dataset(X_pool, y), 31)
    bst.set_feature_pool(pool)
    compressed = flc.compress(bst, "auto", goal="interpretability", sign_only=True)
    np.testing.assert_array_equal(compressed.predict(X) > 0.5, bst.predict(X) > 0.5)
