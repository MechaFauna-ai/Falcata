# coding: utf-8
"""Tests for Algebraic Decision Diagrams (ADD) lossless forest compression."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_classification, make_regression
from sklearn.model_selection import train_test_split

import falcata as flc
from falcata.compressor import AddModel, available_compressors


def test_add_registered() -> None:
    avail = available_compressors()
    assert "algebraic-decision-diagram" in avail
    assert "add" in avail


@pytest.mark.parametrize("var_order", ["frequency", "top_down", "index"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_add_exact_parity_binary_and_regression(var_order: str, dtype: Any) -> None:
    X, y = make_regression(n_samples=300, n_features=6, n_informative=5, noise=1.5, random_state=42)
    X = X.astype(dtype)
    y = y.astype(np.float32)

    bst = flc.train(
        {
            "objective": "regression",
            "max_depth": 3,
            "num_leaves": 6,
            "learning_rate": 0.25,
            "min_data_in_leaf": 10,
            "verbosity": -1,
            "seed": 42,
        },
        flc.Dataset(X, label=y),
        num_boost_round=6,
    )

    add_model = bst.compress("algebraic-decision-diagram", mode="exact", var_order=var_order)
    assert isinstance(add_model, AddModel)
    assert add_model.stats.extra["num_dags"] == 1
    assert add_model.stats.extra["infeasible_eliminated"] > 0

    np.testing.assert_allclose(
        add_model.predict(X, num_threads=1), bst.predict(X, num_threads=1), rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        add_model.predict(X, num_threads=4), bst.predict(X, num_threads=4), rtol=1e-10, atol=1e-10
    )


def test_add_sign_mode_and_rf_average_output() -> None:
    X, y = load_breast_cancer(return_X_y=True)
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    rf = flc.train(
        {
            "boosting": "rf",
            "objective": "binary",
            "max_depth": 3,
            "num_leaves": 6,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.6,
            "min_data_in_leaf": 10,
            "verbosity": -1,
            "seed": 13,
        },
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=10,
    )

    add_exact = rf.compress("add", mode="exact")
    np.testing.assert_allclose(add_exact.predict(X_te), rf.predict(X_te), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        add_exact.predict(X_te, raw_score=True),
        rf.predict(X_te, raw_score=True),
        rtol=1e-9,
        atol=1e-9,
    )

    add_sign = rf.compress("add", mode="sign")
    np.testing.assert_array_equal(add_sign.predict(X_te) > 0.5, rf.predict(X_te) > 0.5)


def test_add_lossless_block_partitioning_on_large_gbdt() -> None:
    X, y = make_classification(n_samples=600, n_features=12, n_informative=8, random_state=9)
    X = X.astype(np.float32)
    y = y.astype(np.float32)

    bst = flc.train(
        {
            "objective": "binary",
            "max_depth": 4,
            "num_leaves": 15,
            "learning_rate": 0.1,
            "min_data_in_leaf": 10,
            "verbosity": -1,
            "seed": 9,
        },
        flc.Dataset(X, label=y),
        num_boost_round=40,
    )

    # Tight max_nodes forces lossless multi-DAG partitioning instead of exponential blowup.
    add_blocks = bst.compress("add", mode="exact", max_nodes=4000)
    assert add_blocks.stats.extra["num_dags"] > 1
    np.testing.assert_allclose(add_blocks.predict(X), bst.predict(X), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        add_blocks.predict(X, raw_score=True),
        bst.predict(X, raw_score=True),
        rtol=1e-9,
        atol=1e-9,
    )


def test_add_nan_handling_exact() -> None:
    rng = np.random.default_rng(123)
    X, y = make_regression(n_samples=400, n_features=6, n_informative=5, random_state=123)
    X = X.astype(np.float32)
    mask = rng.random(X.shape) < 0.15
    X[mask] = np.nan

    bst = flc.train(
        {"objective": "regression", "max_depth": 3, "num_leaves": 7, "verbosity": -1, "seed": 123},
        flc.Dataset(X, label=y.astype(np.float32)),
        num_boost_round=5,
    )
    add_model = bst.compress("add", mode="exact")
    np.testing.assert_allclose(add_model.predict(X), bst.predict(X), rtol=1e-9, atol=1e-9)


def test_add_train_diverse_ensemble_sklearn_and_roundtrip(tmp_path: Path) -> None:
    X, y = load_breast_cancer(return_X_y=True)
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    # 1. train(..., compression="algebraic-decision-diagram")
    dtrain = flc.Dataset(X_tr, label=y_tr)
    params = {"objective": "binary", "max_depth": 3, "num_leaves": 6, "verbosity": -1, "seed": 42}
    bst_raw = flc.train(params, dtrain, num_boost_round=8, compression=None)
    comp = flc.train(params, dtrain, num_boost_round=8, compression="algebraic-decision-diagram")
    np.testing.assert_allclose(comp.predict(X_te), bst_raw.predict(X_te), rtol=1e-9, atol=1e-9)

    # 2. Save / Load binary serialization roundtrip
    out_file = tmp_path / "model.fadd"
    comp.save(out_file)
    reloaded = AddModel.load(out_file)
    np.testing.assert_allclose(reloaded.predict(X_te), bst_raw.predict(X_te), rtol=1e-12, atol=1e-12)

    # 3. DiverseEnsemble with compression
    specs = [
        flc.ModelSpec(
            name="gbdt_s",
            params={"boosting": "gbdt", "max_depth": 3, "num_leaves": 7, "learning_rate": 0.15},
            num_boost_round=10,
            early_stopping_rounds=0,
        ),
        flc.ModelSpec(
            name="rf_s",
            params={
                "boosting": "rf",
                "max_depth": 3,
                "num_leaves": 7,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "feature_fraction": 0.7,
                "rf_breiman_leaves": True,
            },
            num_boost_round=10,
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
    orig_pred = ens.predict(X_te)
    add_ens = ens.compress("add", mode="exact", max_nodes=20_000)
    np.testing.assert_allclose(add_ens.predict(X_te), orig_pred, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ens.predict(X_te), orig_pred, rtol=1e-9, atol=1e-9)

    # 4. sklearn FalcataClassifier
    clf = flc.FalcataClassifier(
        max_depth=3,
        num_leaves=6,
        n_estimators=8,
        verbosity=-1,
        random_state=42,
        compression="add",
    )
    clf.fit(X_tr, y_tr.astype(int))
    np.testing.assert_allclose(clf.predict_proba(X_te)[:, 1], clf.booster_.predict(X_te), rtol=1e-9, atol=1e-9)
