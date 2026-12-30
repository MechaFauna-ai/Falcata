# coding: utf-8
"""Tests for Model Compilers (Treelite-C, LLVM IR / lleaves, Hummingbird Tensor/GEMM, GPU FIL)."""

import copy
import gc
import pickle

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
        # a CPU build, or a CUDA build on a machine without a GPU
        if "USE_CUDA=ON" in str(exc) or "no CUDA-capable device" in str(exc):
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


def test_compilers_copy_pickle_nan_and_relative_tmpdir(tmp_path, monkeypatch) -> None:
    rng = np.random.default_rng(77)
    X = rng.standard_normal((120, 6)).astype(np.float32)
    y = ((X[:, 0] + 0.5 * X[:, 1]) > 0).astype(np.float32)
    bst = flc.train(
        {"objective": "binary", "max_depth": 4, "num_leaves": 15, "verbosity": -1, "seed": 77},
        flc.Dataset(X, label=y),
        num_boost_round=12,
    )
    ref_prob = bst.predict(X, device="cpu", num_threads=1)

    # Tensor model supports shallow copy, deepcopy, and pickle round-trip, plus max_leaves_per_block <= 0 default.
    tm = bst.compress("compiler-tensor", max_leaves_per_block=0, batch_size=32)
    assert tm.stats.extra["num_blocks"] == 1
    tm_shallow = copy.copy(tm)
    tm_deep = copy.deepcopy(tm)
    tm_unpickled = pickle.loads(pickle.dumps(tm))
    np.testing.assert_allclose(tm_shallow.predict(X), ref_prob, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(tm_deep.predict(X), ref_prob, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(tm_unpickled.predict(X), ref_prob, rtol=1e-6, atol=1e-6)
    del tm_shallow
    gc.collect()
    np.testing.assert_allclose(tm.predict(X), ref_prob, rtol=1e-6, atol=1e-6)

    # Native C model: shallow copy shares refcounted handle safely; pickle/deepcopy raise TypeError cleanly;
    # relative TMPDIR + chdir still cleans up temporary directory on destruction.
    rel_tmp = tmp_path / "rel_tmp"
    other_dir = tmp_path / "other_cwd"
    rel_tmp.mkdir()
    other_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TMPDIR", "rel_tmp")
    cm = bst.compress("compiler-c", opt_level=1)
    cm_copy = copy.copy(cm)
    np.testing.assert_allclose(cm_copy.predict(X), ref_prob, rtol=1e-6, atol=1e-6)
    with pytest.raises(TypeError, match="cannot be pickled"):
        pickle.dumps(cm)
    with pytest.raises(TypeError, match="cannot be deep-copied"):
        copy.deepcopy(cm)
    monkeypatch.chdir(other_dir)
    del cm_copy
    gc.collect()
    np.testing.assert_allclose(cm.predict(X), ref_prob, rtol=1e-6, atol=1e-6)
    del cm
    gc.collect()
    assert list(rel_tmp.iterdir()) == []

    # NaN leaf value propagates through binary sigmoid in CompiledTensorModel.
    bst_nan = flc.train(
        {"objective": "binary", "max_depth": 3, "num_leaves": 7, "verbosity": -1, "seed": 77},
        flc.Dataset(X, label=y),
        num_boost_round=5,
    )
    bst_nan.set_leaf_output(0, 0, float("nan"))
    tm_nan = bst_nan.compress("compiler-tensor")
    raw_nan = tm_nan.predict(X, raw_score=True)
    prob_nan = tm_nan.predict(X, raw_score=False)
    nan_mask = np.isnan(raw_nan)
    assert np.any(nan_mask)
    assert np.all(np.isnan(prob_nan[nan_mask]))
