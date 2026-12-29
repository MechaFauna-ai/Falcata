# coding: utf-8
"""Regression tests for pickling and deepcopying FitManyResult, multilabel, and iRF models (issue #1492)."""

import copy
import ctypes
import dataclasses
import gc
import os
import pickle
import subprocess
import sys
import threading
import zlib

import numpy as np
import pytest

import falcata as flc
from falcata import irf, multilabel
from falcata.basic import _LIB, FalcataError, _safe_call

DEVICES = ["cpu", "cuda"] if os.environ.get("TASK", "") == "cuda" else ["cpu"]


def _make_data(seed: int = 0, n: int = 240, p: int = 4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    Y_bin = np.column_stack(
        [
            (X[:, 0] + 0.5 * X[:, 1] > 0.0).astype(np.int32),
            (X[:, 1] - 0.5 * X[:, 2] + 0.4 * (X[:, 0] > 0.0) > 0.0).astype(np.int32),
            (X[:, 2] + X[:, 3] > 0.2).astype(np.int32),
        ]
    )
    Y_reg = np.column_stack(
        [
            2.0 * X[:, 0] - X[:, 1] + 0.2 * rng.normal(size=n),
            X[:, 1] * X[:, 2] + 0.2 * rng.normal(size=n),
        ]
    ).astype(np.float32)
    return X, Y_bin, Y_reg


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("learner", ["gbdt", "rf", "extra_trees"])
@pytest.mark.parametrize("clone_fn", [lambda obj: pickle.loads(pickle.dumps(obj)), copy.deepcopy])
def test_fit_many_result_pickle_and_deepcopy_exact_parity(device, learner, clone_fn):
    """FitManyResult with keep_models=True must round-trip via pickle/deepcopy with bit-identical predictions."""
    X, Y_bin, Y_reg = _make_data(seed=1)
    X_test = X[:40].copy()
    X_test[0, 0] = np.nan
    X_test[5, 2] = np.nan
    Y_mixed = np.column_stack([Y_reg[:, 0], Y_bin[:, 0].astype(np.float32)])

    res = flc.fit_many(
        X,
        Y_mixed,
        learner=learner,
        tasks=["regression", "binary"],
        n_estimators=12,
        max_depth=3,
        bootstrap=(learner == "rf"),
        keep_models=True,
        device=device,
        num_threads=2,
    )
    pred_orig = res.predict(X_test)
    raw_orig = res.predict(X_test, raw_score=True)
    paths_orig = irf.export_decision_paths(res)

    cloned = clone_fn(res)
    # Closing the original must not affect the cloned native handle (and vice versa).
    res.close()
    assert res._model_handle is None

    np.testing.assert_array_equal(cloned.predict(X_test), pred_orig)
    np.testing.assert_array_equal(cloned.predict(X_test, raw_score=True), raw_orig)
    np.testing.assert_array_equal(cloned.importances_gain, res.importances_gain)
    np.testing.assert_array_equal(cloned.n_iters, res.n_iters)

    paths_cloned = irf.export_decision_paths(cloned)
    assert paths_cloned.n_paths == paths_orig.n_paths
    np.testing.assert_array_equal(paths_cloned.leaf_value, paths_orig.leaf_value)
    np.testing.assert_array_equal(paths_cloned.leaf_weight, paths_orig.leaf_weight)
    np.testing.assert_array_equal(paths_cloned.features, paths_orig.features)
    np.testing.assert_array_equal(paths_cloned.signs, paths_orig.signs)
    cloned.close()


@pytest.mark.parametrize("clone_fn", [lambda obj: pickle.loads(pickle.dumps(obj)), copy.deepcopy])
def test_fit_many_result_without_kept_models_and_after_close(clone_fn):
    """FitManyResult with keep_models=False or after close() must pickle and deepcopy cleanly."""
    X, _, Y_reg = _make_data(seed=2)
    res_no_keep = flc.fit_many(X, Y_reg, n_estimators=5, keep_models=False, device="cpu", num_threads=1)
    cloned_no_keep = clone_fn(res_no_keep)
    assert cloned_no_keep._model_handle is None
    np.testing.assert_array_equal(cloned_no_keep.importances_gain, res_no_keep.importances_gain)
    with pytest.raises(ValueError, match="not retained"):
        cloned_no_keep.predict(X)

    res_closed = flc.fit_many(X, Y_reg, n_estimators=5, keep_models=True, device="cpu", num_threads=1)
    res_closed.close()
    cloned_closed = clone_fn(res_closed)
    assert cloned_closed._model_handle is None
    with pytest.raises(ValueError, match="not retained"):
        cloned_closed.predict(X)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("clone_fn", [lambda obj: pickle.loads(pickle.dumps(obj)), copy.deepcopy])
def test_multilabel_chains_and_irf_pickle_and_deepcopy(device, clone_fn):
    """All multilabel estimators, classifier chains, IRFResult, and IterativeRandomForest must pickle and deepcopy."""
    X, Y_bin, Y_reg = _make_data(seed=3)
    kw = {"n_estimators": 10, "max_depth": 3, "device": device, "num_threads": 2}

    clf = multilabel.MultiOutputFalcataClassifier(**kw).fit(X, Y_bin)
    reg = multilabel.MultiOutputFalcataRegressor(**kw).fit(X, Y_reg)
    chain = multilabel.FalcataClassifierChain(order=[2, 0, 1], **kw).fit(X, Y_bin)
    chain_ens = multilabel.FalcataClassifierChainEnsemble(n_chains=3, **kw).fit(X, Y_bin)
    irf_res = irf.irf(X, Y_bin[:, 0], n_iter=2, n_bootstrap=2, **kw)
    irf_est = irf.IterativeRandomForest(
        n_iter=2, n_bootstrap=2, n_estimators=10, max_depth=3, device=device, n_jobs=2
    ).fit(X, Y_bin[:, 0])

    for est, method in [
        (clf, "predict_proba"),
        (reg, "predict"),
        (chain, "predict_proba"),
        (chain_ens, "predict_proba"),
        (irf_res, "predict"),
        (irf_est, "predict_proba"),
    ]:
        expected = getattr(est, method)(X[:30])
        cloned = clone_fn(est)
        actual = getattr(cloned, method)(X[:30])
        np.testing.assert_array_equal(actual, expected)

    # Also check IRFResult interactions & close independence.
    irf_cloned = clone_fn(irf_res)
    irf_res.close()
    assert len(irf_cloned.interactions) == len(irf_res.interactions)
    np.testing.assert_array_equal(irf_cloned.feature_importances_, irf_res.feature_importances_)
    _ = irf_cloned.predict(X[:10])
    irf_cloned.close()


def _with_crc32(payload_without_crc: bytes) -> bytes:
    crc = zlib.crc32(payload_without_crc) & 0xFFFFFFFF
    return payload_without_crc + crc.to_bytes(4, "little")


def test_fit_many_load_from_buffer_refuses_corrupted_buffers():
    """FLC_FitManyModelLoadFromBuffer must cleanly reject bit-flips, checksum mismatches, and malformed buffers."""
    X, _, Y_reg = _make_data(seed=4, n=80, p=4)
    res = flc.fit_many(X, Y_reg, n_estimators=4, max_depth=2, keep_models=True, device="cpu", num_threads=1)
    size = ctypes.c_int64(0)
    _safe_call(_LIB.FLC_FitManyModelSaveToBuffer(res._model_handle, ctypes.c_int64(0), ctypes.byref(size), None))
    buf = ctypes.create_string_buffer(size.value)
    _safe_call(_LIB.FLC_FitManyModelSaveToBuffer(res._model_handle, size, ctypes.byref(size), buf))
    valid = buf.raw
    res.close()

    # Flipping a single bit (e.g., sign bit of base_score[0]) must fail checksum validation.
    bit_flipped = bytearray(valid)
    bit_flipped[39] ^= 0x80
    out_handle = ctypes.c_void_p()
    with pytest.raises(FalcataError, match="checksum mismatch"):
        _safe_call(
            _LIB.FLC_FitManyModelLoadFromBuffer(
                ctypes.c_char_p(bytes(bit_flipped)),
                ctypes.c_int64(len(bit_flipped)),
                ctypes.byref(out_handle),
            )
        )
    assert not out_handle.value

    body = valid[:-4]
    nan_f64 = np.float64(np.nan).tobytes()
    # Layout for n_models=2, max_depth=2 (hsz=7):
    # header(24) + task_types(8) + base_scores(16) + tree_offsets(12) = 60 bytes before tree 0.
    # Tree 0: max_depth(4) + hsz(4) + feature(28) + bin_thr(7) + default_left(7) + value(56) + split_threshold(56) + leaf_count(28).
    bad_payloads = [
        (b"", "truncated"),
        (b"NOPE" + valid[4:], "invalid magic"),
        (valid[:4] + (99).to_bytes(4, "little") + valid[8:], "unsupported format version"),
        (valid[:-1], "checksum mismatch"),
        (valid + b"\x00", "checksum mismatch"),
        (valid[:16], "truncated"),
        # Also verify structural/value validators even when the CRC-32 trailer is recomputed.
        (_with_crc32(body[:16] + (99).to_bytes(4, "little") + body[20:]), "invalid learner_type"),
        (_with_crc32(body[:56] + (999).to_bytes(4, "little") + body[60:]), "invalid tree_offsets"),
        (_with_crc32(body[:64] + (5).to_bytes(4, "little") + body[68:]), "invalid heap_size"),
        (_with_crc32(body[:68] + (8).to_bytes(4, "little") + body[72:]), "feature index 8 out of range"),
        (_with_crc32(body[:80] + (0).to_bytes(4, "little") + body[84:]), "lacks children"),
        (_with_crc32(body[:-4] + (-1).to_bytes(4, "little", signed=True)), "negative leaf_count"),
        (_with_crc32(body[:32] + nan_f64 + body[40:]), "non-finite base_score"),
        (_with_crc32(body[:103] + bytes([2]) + body[104:]), "invalid default_left"),
        (_with_crc32(body[:110] + nan_f64 + body[118:]), "non-finite node value"),
        (_with_crc32(body[:166] + nan_f64 + body[174:]), "non-finite split_threshold"),
    ]
    for payload, expected_err in bad_payloads:
        out_handle = ctypes.c_void_p()
        with pytest.raises(FalcataError, match=expected_err):
            _safe_call(
                _LIB.FLC_FitManyModelLoadFromBuffer(
                    ctypes.c_char_p(payload),
                    ctypes.c_int64(len(payload)),
                    ctypes.byref(out_handle),
                )
            )
        assert not out_handle.value


def test_fit_many_serialization_rejects_non_finite_model_values():
    """Serialization must fail fast on diverged models with non-finite leaf values rather than writing unreadable bytes."""
    X, _, Y_reg = _make_data(seed=7, n=80, p=4)
    res = flc.fit_many(
        X,
        Y_reg[:, :1],
        learner="gbdt",
        tasks="regression",
        learning_rate=10.0,
        n_estimators=500,
        max_depth=2,
        keep_models=True,
        device="cpu",
        num_threads=1,
    )
    try:
        with pytest.raises(FalcataError, match="non-finite"):
            pickle.dumps(res)
    finally:
        res.close()


def test_fit_many_result_dataclass_conversions_and_early_predict_check():
    """FitManyResult supports asdict/astuple without live models, preserves models via replace(), and rejects predict() early."""
    X, _, Y_reg = _make_data(seed=8, n=60, p=4)
    res = flc.fit_many(X, Y_reg, n_estimators=4, keep_models=False, device="cpu", num_threads=1)
    as_d = dataclasses.asdict(res)
    as_t = dataclasses.astuple(res)
    assert "importances_gain" in as_d
    assert len(as_t) > 0

    class _ExplodingSparse:
        def toarray(self):
            raise AssertionError("predict() should reject closed/non-retained models before densifying X")

    with pytest.raises(ValueError, match="not retained"):
        res.predict(_ExplodingSparse())

    res_kept = flc.fit_many(X, Y_reg, n_estimators=4, keep_models=True, device="cpu", num_threads=1)
    expected = res_kept.predict(X[:15])
    replaced = dataclasses.replace(res_kept, train_predictions=None)
    np.testing.assert_array_equal(replaced.predict(X[:15]), expected)
    unpickled_replaced = pickle.loads(pickle.dumps(replaced))
    np.testing.assert_array_equal(unpickled_replaced.predict(X[:15]), expected)
    replaced_after_unpickle = dataclasses.replace(unpickled_replaced, train_predictions=None)
    np.testing.assert_array_equal(replaced_after_unpickle.predict(X[:15]), expected)
    unpickled_replaced.close()

    res_kept.close()
    assert "importances_gain" in dataclasses.asdict(res_kept)
    with pytest.raises(ValueError, match="not retained"):
        res_kept.predict(_ExplodingSparse())
    with pytest.raises(ValueError, match="not retained"):
        replaced.predict(_ExplodingSparse())


def test_fit_many_close_during_gc_cycle_and_atexit_does_not_double_free():
    """Calling close() from a cyclic __del__ or atexit after weakref.finalize ran must never double-free."""
    X, _, Y_reg = _make_data(seed=10, n=40, p=4)

    # 1. Cyclic GC case: weakref.finalize may run before Owner.__del__ calls res.close().
    class _CyclicOwner:
        def __init__(self, r):
            self.res = r
            self.self_ref = self

        def __del__(self):
            self.res.close()

    owner = _CyclicOwner(flc.fit_many(X, Y_reg, n_estimators=3, keep_models=True, device="cpu", num_threads=1))
    del owner
    gc.collect()

    # 2. Reentrant GC during predict() / pickle.dumps() must not deadlock on _STATE_SWAP_LOCK.
    live = flc.fit_many(X, Y_reg, n_estimators=3, keep_models=True, device="cpu", num_threads=1)
    old_thresholds = gc.get_threshold()
    try:
        gc.set_threshold(1, 1, 1)
        for _ in range(5):
            _ = _CyclicOwner(flc.fit_many(X, Y_reg, n_estimators=2, keep_models=True, device="cpu", num_threads=1))
            _ = live.predict(X[:10], num_threads=1)
            loaded = pickle.loads(pickle.dumps(live))
            loaded.close()
    finally:
        gc.set_threshold(*old_thresholds)
        live.close()

    # 3. Subprocess interpreter-exit case: atexit handler calling res.close() must exit cleanly.
    script = (
        "import atexit, numpy as np, falcata as flc\n"
        "X = np.ones((24, 3), dtype=np.float32)\n"
        "y = np.arange(24, dtype=np.float32)\n"
        "holder = []\n"
        "atexit.register(lambda: holder[0].close())\n"
        "holder.append(flc.fit_many(X, y, n_estimators=2, keep_models=True, device='cpu', num_threads=1))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess exited with {proc.returncode}: stderr={proc.stderr!r}"


def test_fit_many_concurrent_predict_export_pickle_and_setstate():
    """Concurrent predict(), export_decision_paths(), pickle.dumps(), and __setstate__() must remain safe."""
    X, _, Y_reg = _make_data(seed=9, n=120, p=4)
    res_a = flc.fit_many(X, Y_reg, n_estimators=5, max_depth=3, keep_models=True, device="cpu", num_threads=1)
    res_b = flc.fit_many(X, Y_reg[:, :1], n_estimators=8, max_depth=3, keep_models=True, device="cpu", num_threads=1)
    state_a = res_a.__getstate__()
    state_b = res_b.__getstate__()
    pred_a = res_a.predict(X[:20], num_threads=1)
    pred_b = res_b.predict(X[:20], num_threads=1)
    res_b.close()

    errors = []

    def worker_predict():
        try:
            for _ in range(30):
                p = res_a.predict(X[:20], num_threads=1)
                if p.shape == pred_a.shape:
                    np.testing.assert_array_equal(p, pred_a)
                else:
                    np.testing.assert_array_equal(p, pred_b)
        except Exception as exc:
            errors.append(exc)

    def worker_export():
        try:
            for _ in range(25):
                paths = irf.export_decision_paths(res_a)
                assert paths.n_models in (1, 2)
                assert paths.n_paths > 0
        except Exception as exc:
            errors.append(exc)

    def worker_pickle():
        try:
            for _ in range(20):
                loaded = pickle.loads(pickle.dumps(res_a))
                loaded.close()
        except Exception as exc:
            errors.append(exc)

    def worker_swap():
        try:
            for i in range(20):
                res_a.__setstate__(state_b if i % 2 == 0 else state_a)
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=worker_predict),
        threading.Thread(target=worker_predict),
        threading.Thread(target=worker_export),
        threading.Thread(target=worker_pickle),
        threading.Thread(target=worker_swap),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    res_a.close()
    assert not errors, f"Concurrent operations raised: {errors!r}"


def test_fit_many_setstate_validates_dimensions_and_releases_old_handle():
    """__setstate__ must reject mismatched dimensions and release any prior native handle cleanly."""
    X, _, Y_reg = _make_data(seed=5, n=80, p=4)
    res1 = flc.fit_many(X, Y_reg, n_estimators=4, max_depth=2, keep_models=True, device="cpu", num_threads=1)
    res2 = flc.fit_many(X, Y_reg, n_estimators=5, max_depth=2, keep_models=True, device="cpu", num_threads=1)
    pred2 = res2.predict(X[:10])
    state2 = res2.__getstate__()
    res2.close()

    # Mismatched _n_models must fail before clobbering res1's existing handle.
    bad_state = dict(state2)
    bad_state["_n_models"] = 999
    old_finalizer = res1._finalizer
    with pytest.raises(ValueError, match="_n_models"):
        res1.__setstate__(bad_state)
    assert old_finalizer is not None
    assert old_finalizer.alive

    # Valid __setstate__ replaces and frees the old handle immediately.
    res1.__setstate__(state2)
    assert not old_finalizer.alive
    np.testing.assert_array_equal(res1.predict(X[:10]), pred2)
    res1.close()


def test_fit_many_rejects_invalid_task_type():
    """Invalid integer task_types must be rejected at fit time rather than failing later during pickle."""
    X, _, Y_reg = _make_data(seed=6, n=60, p=4)
    with pytest.raises(FalcataError, match="invalid task_type"):
        flc.fit_many(X, Y_reg, tasks=[2, 0], n_estimators=3, keep_models=True, device="cpu", num_threads=1)
