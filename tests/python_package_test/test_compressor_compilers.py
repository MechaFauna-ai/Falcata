# coding: utf-8
"""Tests for Model Compilers (Treelite-C, LLVM IR / lleaves, Hummingbird Tensor/GEMM, GPU FIL)."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_classification, make_regression
from sklearn.model_selection import train_test_split

import falcata as flc
from falcata.compressor import (
    CompiledCModel,
    CompiledFilGpuModel,
    CompiledLlvmModel,
    CompiledTensorModel,
    available_compressors,
)


def test_compilers_registered() -> None:
    avail = available_compressors()
    for name in ["compiler", "compiler-c", "compiler-llvm", "compiler-tensor", "compiler-fil"]:
        assert name in avail


def _skip_if_no_cuda_fil(exc: Exception) -> None:
    if "USE_CUDA=ON" in str(exc) or "CUDA" in str(exc):
        pytest.skip(f"CUDA FIL unavailable in this build: {exc}")
    raise exc


@pytest.mark.parametrize("backend", ["compiler-c", "compiler-llvm", "compiler-tensor", "compiler-fil"])
def test_compilers_exact_parity_binary_and_rf_and_nans(backend: str) -> None:
    rng = np.random.default_rng(42)
    X, y = make_classification(n_samples=600, n_features=12, n_informative=8, random_state=42)
    X = X.astype(np.float32)
    X[rng.random(X.shape) < 0.1] = np.nan
    y = y.astype(np.float32)
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.3, random_state=42)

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
        bst = flc.train(params, flc.Dataset(X_tr, label=y_tr), num_boost_round=25)

        try:
            comp = bst.compress(backend)
        except flc.basic.FalcataError as exc:
            if backend == "compiler-fil":
                _skip_if_no_cuda_fil(exc)
            raise
        expected_cls = {
            "compiler-c": CompiledCModel,
            "compiler-llvm": CompiledLlvmModel,
            "compiler-tensor": CompiledTensorModel,
            "compiler-fil": CompiledFilGpuModel,
        }[backend]
        assert isinstance(comp, expected_cls)

        ref_prob = bst.predict(X_te, device="cpu", num_threads=1)
        ref_raw = bst.predict(X_te, raw_score=True, device="cpu", num_threads=1)
        np.testing.assert_allclose(comp.predict(X_te, num_threads=1), ref_prob, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(comp.predict(X_te, num_threads=4), ref_prob, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(comp.predict(X_te, raw_score=True, num_threads=4), ref_raw, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("backend", ["compiler-c", "compiler-llvm", "compiler-tensor", "compiler-fil"])
def test_compilers_regression_exact_parity(backend: str) -> None:
    X, y = make_regression(n_samples=500, n_features=10, n_informative=8, random_state=7)
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    bst = flc.train(
        {"objective": "regression", "max_depth": 5, "num_leaves": 31, "verbosity": -1, "seed": 7},
        flc.Dataset(X, label=y),
        num_boost_round=20,
    )
    try:
        comp = flc.compress(bst, backend)
    except flc.basic.FalcataError as exc:
        if backend == "compiler-fil":
            _skip_if_no_cuda_fil(exc)
        raise
    ref = bst.predict(X, device="cpu", num_threads=1)
    np.testing.assert_allclose(comp.predict(X), ref, rtol=1e-6, atol=1e-6)


def test_compilers_train_diverse_ensemble_and_sklearn() -> None:
    X, y = load_breast_cancer(return_X_y=True)
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    params = {"objective": "binary", "max_depth": 4, "num_leaves": 15, "verbosity": -1, "seed": 42}
    dtrain = flc.Dataset(X_tr, label=y_tr)
    bst = flc.train(params, dtrain, num_boost_round=20, compression=None)
    comp = flc.train(params, dtrain, num_boost_round=20, compression="compiler", compression_kwargs={"backend": "llvm"})
    np.testing.assert_allclose(comp.predict(X_te), bst.predict(X_te), rtol=1e-6, atol=1e-6)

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
                "max_depth": 4,
                "num_leaves": 15,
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
    try:
        fil = ens.compress("compiler-fil")
    except flc.basic.FalcataError as exc:
        if "USE_CUDA=ON" in str(exc):
            fil = None
        else:
            raise
    if fil is not None:
        assert isinstance(fil, CompiledFilGpuModel)
        np.testing.assert_allclose(fil.predict(X_te), orig, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(ens.predict(X_te), orig, rtol=1e-6, atol=1e-6)

    clf = flc.FalcataClassifier(
        max_depth=4,
        num_leaves=15,
        n_estimators=20,
        verbosity=-1,
        random_state=42,
        compression="compiler-c",
    ).fit(X_tr, y_tr.astype(int))
    np.testing.assert_allclose(clf.predict_proba(X_te)[:, 1], clf.booster_.predict(X_te), rtol=1e-6, atol=1e-6)
