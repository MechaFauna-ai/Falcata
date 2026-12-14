# coding: utf-8
"""Tests for QuickScorer, v-QuickScorer (AVX2), and RapidScorer lossless compressors."""

from typing import Any

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_classification, make_regression
from sklearn.model_selection import train_test_split

import falcata as flc
from falcata.compressor import QuickScorerModel, available_compressors


def test_quickscorer_variants_registered() -> None:
    avail = available_compressors()
    assert "quickscorer" in avail
    assert "v-quickscorer" in avail
    assert "rapidscorer" in avail


@pytest.mark.parametrize("variant", ["quickscorer", "v-quickscorer", "rapidscorer"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_quickscorer_exact_parity_gbdt_and_wide_trees(variant: str, dtype: Any) -> None:
    X, y = make_classification(n_samples=1500, n_features=16, n_informative=12, random_state=42)
    X = X.astype(dtype)
    y = y.astype(np.float32)
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.3, random_state=42)

    # Train deep trees with >64 leaves to exercise both single-word and wide multi-word bitvectors.
    bst = flc.train(
        {
            "objective": "binary",
            "max_depth": 8,
            "num_leaves": 127,
            "learning_rate": 0.08,
            "min_data_in_leaf": 5,
            "verbosity": -1,
            "seed": 42,
        },
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=30,
    )

    qs = bst.compress(variant)
    assert isinstance(qs, QuickScorerModel)
    assert qs.stats.extra["num_wide_trees"] > 0
    if variant == "rapidscorer":
        assert qs.stats.extra["threshold_dedup_ratio"] >= 1.0

    np.testing.assert_allclose(qs.predict(X_te, num_threads=1), bst.predict(X_te, num_threads=1), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(qs.predict(X_te, num_threads=4), bst.predict(X_te, num_threads=4), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        qs.predict(X_te, raw_score=True, num_threads=4),
        bst.predict(X_te, raw_score=True, num_threads=4),
        rtol=1e-9,
        atol=1e-9,
    )


@pytest.mark.parametrize("variant", ["quickscorer", "v-quickscorer", "rapidscorer"])
def test_quickscorer_rf_average_output_and_nans(variant: str) -> None:
    rng = np.random.default_rng(17)
    X, y = make_regression(n_samples=600, n_features=10, n_informative=8, random_state=17)
    X = X.astype(np.float32)
    X[rng.random(X.shape) < 0.15] = np.nan
    y = y.astype(np.float32)

    rf = flc.train(
        {
            "boosting": "rf",
            "objective": "regression",
            "max_depth": 5,
            "num_leaves": 31,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.7,
            "verbosity": -1,
            "seed": 17,
        },
        flc.Dataset(X, label=y),
        num_boost_round=25,
    )

    qs = rf.compress(variant)
    np.testing.assert_allclose(qs.predict(X), rf.predict(X), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(qs.predict(X, raw_score=True), rf.predict(X, raw_score=True), rtol=1e-9, atol=1e-9)


def test_quickscorer_train_diverse_ensemble_and_sklearn() -> None:
    X, y = load_breast_cancer(return_X_y=True)
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    params = {
        "objective": "binary",
        "max_depth": 5,
        "num_leaves": 31,
        "verbosity": -1,
        "seed": 42,
        "deterministic": True,
        "num_threads": 2,
    }
    dtrain = flc.Dataset(X_tr, label=y_tr)
    bst = flc.train(params, dtrain, num_boost_round=40, compression=None)
    comp = flc.train(params, dtrain, num_boost_round=40, compression="rapidscorer")
    np.testing.assert_allclose(comp.predict(X_te), bst.predict(X_te), rtol=1e-9, atol=1e-9)

    specs = [
        flc.ModelSpec(
            name="gbdt_s",
            params={"boosting": "gbdt", "max_depth": 4, "num_leaves": 15, "learning_rate": 0.1},
            num_boost_round=20,
            early_stopping_rounds=0,
        ),
        flc.ModelSpec(
            name="rf_s",
            params={
                "boosting": "rf",
                "max_depth": 5,
                "num_leaves": 31,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "feature_fraction": 0.7,
                "rf_breiman_leaves": True,
            },
            num_boost_round=20,
            early_stopping_rounds=0,
        ),
    ]
    ens = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        nfold=3,
        selector="nn_logistic",
        include_oblique=False,
        device_type="cpu",
        seed=42,
    ).fit(X_tr, y_tr)
    orig = ens.predict(X_te)
    rs = ens.compress("rapidscorer")
    np.testing.assert_allclose(rs.predict(X_te), orig, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ens.predict(X_te), orig, rtol=1e-9, atol=1e-9)

    clf = flc.FalcataClassifier(
        max_depth=4,
        num_leaves=15,
        n_estimators=25,
        verbosity=-1,
        random_state=42,
        compression="v-quickscorer",
    ).fit(X_tr, y_tr.astype(int))
    np.testing.assert_allclose(clf.predict_proba(X_te)[:, 1], clf.booster_.predict(X_te), rtol=1e-9, atol=1e-9)
