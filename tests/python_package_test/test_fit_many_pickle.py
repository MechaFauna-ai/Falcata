# coding: utf-8
"""Pickle, deepcopy, shallow copy, and handle lifecycle tests for fit_many-backed models (#1492)."""

import concurrent.futures
import copy
import dataclasses
import gc
import os
import pickle

import numpy as np
import pytest

import falcata as flc
from falcata import impute, irf, multilabel

HAS_CUDA = os.environ.get("TASK") == "cuda"
_DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _predict_any(model, X):
    if isinstance(
        model,
        (
            multilabel.MultiOutputFalcataClassifier,
            multilabel.FalcataClassifierChain,
            multilabel.FalcataClassifierChainEnsemble,
            irf.IterativeRandomForest,
        ),
    ):
        return model.predict_proba(X)
    if isinstance(model, impute.MissForestImputer):
        return model.transform(X)
    return model.predict(X)


@pytest.mark.parametrize("device", _DEVICES)
def test_issue_1492_reproducer_all_models_pickle_and_deepcopy(device):
    """Exact issue #1492 reproducer plus IterativeRandomForest across CPU and CUDA."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    X_test = rng.normal(size=(50, 4))
    X_test[3, 1] = np.nan
    Y = (X[:, :2] > 0).astype(int)
    kw = {"n_estimators": 10, "device": device, "num_threads": 1}

    models = [
        multilabel.MultiOutputFalcataClassifier(**kw).fit(X, Y),
        multilabel.MultiOutputFalcataRegressor(**kw).fit(X, Y.astype(float)),
        multilabel.FalcataClassifierChain(**kw).fit(X, Y),
        multilabel.FalcataClassifierChainEnsemble(n_chains=3, **kw).fit(X, Y),
        flc.fit_many(X, Y.astype(float), keep_models=True, **kw),
        irf.irf(X, Y[:, 0], n_iter=2, n_bootstrap=2, **kw),
        irf.IterativeRandomForest(n_iter=2, n_bootstrap=2, n_estimators=10, device=device, n_jobs=1).fit(X, Y[:, 0]),
    ]

    for model in models:
        ref = _predict_any(model, X_test)

        # Pickle across all supported protocols.
        for proto in range(0, pickle.HIGHEST_PROTOCOL + 1):
            restored = pickle.loads(pickle.dumps(model, protocol=proto))
            np.testing.assert_array_equal(_predict_any(restored, X_test), ref)

        # Deep copy produces bit-exact predictions with independent native handle.
        cloned = copy.deepcopy(model)
        np.testing.assert_array_equal(_predict_any(cloned, X_test), ref)

        # Verify independent handle ownership: closing/deleting original leaves copies usable.
        if hasattr(model, "close"):
            model.close()
        elif getattr(model, "_result", None) is not None:
            model._result.close()
        elif getattr(model, "result_", None) is not None:
            model.result_.close()
        gc.collect()
        np.testing.assert_array_equal(_predict_any(cloned, X_test), ref)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("mode", ["jacobi", "sequential"])
def test_missforest_with_missing_values_pickle_and_deepcopy(device, mode):
    """MissForestImputer retains FitManyResult handles when fitted on incomplete data."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(160, 4)).astype(np.float32)
    X[rng.random(X.shape) < 0.15] = np.nan
    X_new = rng.normal(size=(40, 4)).astype(np.float32)
    X_new[rng.random(X_new.shape) < 0.2] = np.nan

    imp = impute.MissForestImputer(
        max_iter=2,
        n_estimators=8,
        max_depth=4,
        mode=mode,
        device=device,
        num_threads=1,
    )
    res = imp.fit_transform(X)
    ref = imp.transform(X_new)

    imp_pkl = pickle.loads(pickle.dumps(imp))
    imp_dc = copy.deepcopy(imp)
    res_pkl = pickle.loads(pickle.dumps(res))

    np.testing.assert_array_equal(imp_pkl.transform(X_new), ref)
    np.testing.assert_array_equal(imp_dc.transform(X_new), ref)
    np.testing.assert_array_equal(res_pkl.imputer.transform(X_new), ref)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("learner", ["gbdt", "rf", "extra_trees"])
def test_fit_many_result_copy_lifecycle_and_export_paths(device, learner):
    """Test shallow copy, deepcopy, pickle, close(), raw_score, and export_decision_paths parity."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 5)).astype(np.float32)
    X[5, 2] = np.nan
    Y = np.column_stack([X[:, 0] - 0.5 * X[:, 1], (X[:, 2] > 0).astype(np.float32)])
    Y = np.nan_to_num(Y, nan=0.0)

    res = flc.fit_many(
        X,
        Y,
        learner=learner,
        tasks=["regression", "binary"],
        n_estimators=8,
        max_depth=3,
        bootstrap=(learner == "rf"),
        keep_models=True,
        device=device,
        num_threads=1,
    )
    ref_pred = res.predict(X)
    ref_raw = res.predict(X, raw_score=True)
    ref_paths = irf.export_decision_paths(res)

    shallow = copy.copy(res)
    deep = copy.deepcopy(res)
    unpickled = pickle.loads(pickle.dumps(res))

    # Every copy must own a distinct native handle.
    handles = {
        res._model_handle.value,
        shallow._model_handle.value,
        deep._model_handle.value,
        unpickled._model_handle.value,
    }
    assert len(handles) == 4

    # Close original; copies remain fully functional and bit-exact.
    res.close()
    res.close()  # idempotent
    gc.collect()

    for other in (shallow, deep, unpickled):
        np.testing.assert_array_equal(other.predict(X), ref_pred)
        np.testing.assert_array_equal(other.predict(X, raw_score=True), ref_raw)
        other_paths = irf.export_decision_paths(other)
        assert other_paths.n_paths == ref_paths.n_paths
        np.testing.assert_array_equal(other_paths.features, ref_paths.features)
        np.testing.assert_array_equal(other_paths.signs, ref_paths.signs)
        np.testing.assert_array_equal(other_paths.leaf_value, ref_paths.leaf_value)
        np.testing.assert_array_equal(other_paths.leaf_weight, ref_paths.leaf_weight)

    # Closing original leaves it picklable with no retained handle.
    closed_roundtrip = pickle.loads(pickle.dumps(res))
    assert closed_roundtrip._model_handle is None
    with pytest.raises(ValueError, match="not retained"):
        closed_roundtrip.predict(X)

    # Concurrent prediction on independent copies.
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(m.predict, X) for m in (shallow, deep, unpickled)]
        for fut in futs:
            np.testing.assert_array_equal(fut.result(), ref_pred)


def test_fit_many_keep_models_false_and_unfitted_estimators():
    """keep_models=False and unfitted estimators pickle and deepcopy cleanly."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 3)).astype(np.float32)
    Y = rng.normal(size=(80, 2)).astype(np.float32)

    res = flc.fit_many(X, Y, n_estimators=4, keep_models=False, device="cpu", num_threads=1)
    for restored in (pickle.loads(pickle.dumps(res)), copy.deepcopy(res), copy.copy(res)):
        assert restored._model_handle is None
        np.testing.assert_array_equal(restored.importances_gain, res.importances_gain)
        with pytest.raises(ValueError, match="not retained"):
            restored.predict(X)

    unfitted = [
        multilabel.MultiOutputFalcataClassifier(n_estimators=5, device="cpu"),
        multilabel.MultiOutputFalcataRegressor(n_estimators=5, device="cpu"),
        multilabel.FalcataClassifierChain(n_estimators=5, device="cpu"),
        multilabel.FalcataClassifierChainEnsemble(n_estimators=5, device="cpu"),
        irf.IterativeRandomForest(n_estimators=5, device="cpu"),
        impute.MissForestImputer(n_estimators=5, device="cpu"),
    ]
    for est in unfitted:
        est_p = pickle.loads(pickle.dumps(est))
        est_d = copy.deepcopy(est)
        assert type(est_p) is type(est)
        assert type(est_d) is type(est)


def test_fit_many_result_corrupted_and_mismatched_state_rejected():
    """Corrupted bytes, bit-flips, and mismatched Python/native dimensions are safely rejected."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 3)).astype(np.float32)
    Y = rng.normal(size=(60, 1)).astype(np.float32)
    res = flc.fit_many(X, Y, n_estimators=4, keep_models=True, device="cpu", num_threads=1)
    state = res.__getstate__()

    # Bad magic rejected.
    bad_magic = dict(state)
    bad_magic["_model_bytes"] = b"BAD_MAGIC_PAYLOAD_1234567890_12345"
    corrupted = flc.FitManyResult.__new__(flc.FitManyResult)
    with pytest.raises(flc.basic.FalcataError, match="invalid FLFM magic"):
        corrupted.__setstate__(bad_magic)
    assert corrupted._model_handle is None
    assert corrupted._finalizer is None

    # Modified header n_features rejected by checksum.
    flipped = bytearray(state["_model_bytes"])
    flipped[12] ^= 0x01
    bad_csum = dict(state)
    bad_csum["_model_bytes"] = bytes(flipped)
    corrupted_csum = flc.FitManyResult.__new__(flc.FitManyResult)
    with pytest.raises(flc.basic.FalcataError, match="checksum mismatch"):
        corrupted_csum.__setstate__(bad_csum)
    assert corrupted_csum._model_handle is None

    # Mismatched Python state dimensions vs native payload rejected and handle freed.
    mismatched = dict(state)
    mismatched["_n_features"] = 99
    bad_dim = flc.FitManyResult.__new__(flc.FitManyResult)
    with pytest.raises(ValueError, match="metadata mismatch"):
        bad_dim.__setstate__(mismatched)
    assert bad_dim._model_handle is None
    assert bad_dim._finalizer is None


def test_fit_many_replace_binned_copy_and_invalid_task_code():
    """dataclasses.replace does not alias native handle; FitManyBinnedMatrix refuses copy/pickle; bad task rejected."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 3)).astype(np.float32)
    Y = rng.normal(size=(60, 1)).astype(np.float32)

    res = flc.fit_many(X, Y, n_estimators=4, keep_models=True, device="cpu", num_threads=1)
    replaced = dataclasses.replace(res, peak_gpu_mb=1.0)
    assert replaced._model_handle is None
    assert replaced._finalizer is None
    res.close()

    binned = flc.FitManyBinnedMatrix(X, num_threads=1)
    try:
        with pytest.raises(TypeError, match="cannot be pickled or copied"):
            pickle.dumps(binned)
        with pytest.raises(TypeError, match="cannot be copied"):
            copy.copy(binned)
        with pytest.raises(TypeError, match="cannot be deep-copied"):
            copy.deepcopy(binned)
    finally:
        binned.close()

    with pytest.raises(ValueError, match="Unknown task code"):
        flc.fit_many(X, Y, tasks=[2], n_estimators=2, device="cpu", num_threads=1)
