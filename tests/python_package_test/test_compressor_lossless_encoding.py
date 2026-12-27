# coding: utf-8
"""Tests for Painsky & Rosset Lossless Entropy Encoding compressor."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_classification, make_regression
from sklearn.model_selection import train_test_split

import falcata as flc
from falcata.compressor import LosslessEncodedModel, available_compressors


def test_lossless_encoding_registered() -> None:
    avail = available_compressors()
    assert "lossless-encoding" in avail
    assert "entropy" in avail


@pytest.mark.parametrize("use_interval_narrowing", [True, False])
@pytest.mark.parametrize("use_depth_conditioning", [True, False])
def test_lossless_encoding_bit_exact_gbdt_and_rf(
    use_interval_narrowing: bool,
    use_depth_conditioning: bool,
) -> None:
    X, y = load_breast_cancer(return_X_y=True)
    X = X.astype(np.float32)
    y = y.astype(np.float32)

    for boosting in ["gbdt", "rf"]:
        params = {
            "boosting": boosting,
            "objective": "binary",
            "max_depth": 5,
            "num_leaves": 31,
            "min_data_in_leaf": 10,
            "verbosity": -1,
            "seed": 42,
        }
        if boosting == "rf":
            params.update({"bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.7})
        else:
            params.update({"learning_rate": 0.1})

        bst = flc.train(params, flc.Dataset(X, label=y), num_boost_round=30)
        enc = bst.compress(
            "lossless-encoding",
            use_interval_narrowing=use_interval_narrowing,
            use_depth_conditioning=use_depth_conditioning,
        )
        assert isinstance(enc, LosslessEncodedModel)
        assert enc.stats.compressed_size_bytes < enc.stats.original_size_bytes

        rebuilt = enc.to_booster()
        assert rebuilt.num_trees() == bst.num_trees()
        # Bit-for-bit identical predictions!
        np.testing.assert_array_equal(rebuilt.predict(X), bst.predict(X))
        np.testing.assert_array_equal(rebuilt.predict(X, raw_score=True), bst.predict(X, raw_score=True))
        np.testing.assert_array_equal(enc.predict(X), bst.predict(X))


def test_lossless_encoding_interval_narrowing_improves_compression() -> None:
    X, y = make_classification(n_samples=2000, n_features=12, n_informative=8, random_state=7)
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    rf = flc.train(
        {
            "boosting": "rf",
            "objective": "binary",
            "max_depth": 8,
            "num_leaves": 127,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.5,
            "min_data_in_leaf": 5,
            "verbosity": -1,
            "seed": 7,
        },
        flc.Dataset(X, label=y),
        num_boost_round=40,
    )
    enc_narrow = rf.compress("lossless-encoding", use_interval_narrowing=True)
    enc_plain = rf.compress("lossless-encoding", use_interval_narrowing=False)
    assert enc_narrow.stats.extra["threshold_idx_bytes"] <= enc_plain.stats.extra["threshold_idx_bytes"]
    np.testing.assert_array_equal(enc_narrow.predict(X), rf.predict(X))


def test_lossless_encoding_regression_nans_save_load(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    X, y = make_regression(n_samples=600, n_features=8, n_informative=6, random_state=19)
    X = X.astype(np.float32)
    X[rng.random(X.shape) < 0.1] = np.nan
    y = y.astype(np.float32)

    bst = flc.train(
        {"objective": "regression", "max_depth": 6, "num_leaves": 45, "verbosity": -1, "seed": 19},
        flc.Dataset(X, label=y),
        num_boost_round=25,
    )
    enc = flc.compress(bst, "lossless-encoding")
    out_file = tmp_path / "model.fenc"
    enc.save(out_file)
    reloaded = LosslessEncodedModel.load(out_file)
    np.testing.assert_array_equal(reloaded.predict(X), bst.predict(X))


def test_lossless_encoding_train_diverse_ensemble_and_sklearn() -> None:
    X, y = load_breast_cancer(return_X_y=True)
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    params = {
        "objective": "binary",
        "max_depth": 4,
        "num_leaves": 15,
        "verbosity": -1,
        "seed": 42,
        "device_type": "cpu",
        "num_threads": 1,
    }
    dtrain = flc.Dataset(X_tr, label=y_tr)
    bst = flc.train(params, dtrain, num_boost_round=25, compression=None)
    enc = flc.train(params, dtrain, num_boost_round=25, compression="lossless-encoding")
    np.testing.assert_array_equal(enc.predict(X_te), bst.predict(X_te))

    specs = [
        flc.ModelSpec(
            name="gbdt_s",
            params={"boosting": "gbdt", "max_depth": 4, "num_leaves": 15, "learning_rate": 0.1},
            num_boost_round=15,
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
            num_boost_round=15,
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
    comp = ens.compress("lossless-encoding")
    np.testing.assert_array_equal(comp.predict(X_te), orig)
    np.testing.assert_array_equal(ens.predict(X_te), orig)

    clf = flc.FalcataClassifier(
        max_depth=4,
        num_leaves=15,
        n_estimators=20,
        verbosity=-1,
        random_state=42,
        compression="lossless-encoding",
    ).fit(X_tr, y_tr.astype(int))
    np.testing.assert_array_equal(clf.predict_proba(X_te)[:, 1], clf.booster_.predict(X_te))
