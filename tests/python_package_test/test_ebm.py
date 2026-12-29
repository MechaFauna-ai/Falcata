# coding: utf-8
"""Unit tests for native CPU/CUDA Explainable Boosting Machine (EBMRegressor / EBMClassifier)."""

import os
import pickle
import tempfile
import threading
from pathlib import Path

import numpy as np
import pytest

import falcata as flc

_RUN_CUDA = os.environ.get("TASK") == "cuda"
_DEVICES = ["cpu", "cuda"] if _RUN_CUDA else ["cpu"]


@pytest.mark.parametrize("device", _DEVICES)
def test_ebm_regressor_additive_fast_and_local_explain(device: str) -> None:
    rng = np.random.default_rng(42)
    n_train, n_test, p = 1500, 300, 5
    X_tr = rng.uniform(-2.0, 2.0, size=(n_train, p)).astype(np.float32)
    y_tr = 2.0 * np.sin(X_tr[:, 0]) + 1.5 * X_tr[:, 1] * X_tr[:, 2] + rng.normal(0.0, 0.05, size=n_train)
    X_te = rng.uniform(-2.0, 2.0, size=(n_test, p)).astype(np.float32)
    y_te = 2.0 * np.sin(X_te[:, 0]) + 1.5 * X_te[:, 1] * X_te[:, 2]

    ebm = flc.EBMRegressor(
        outer_bags=4,
        max_rounds=300,
        max_interaction_rounds=250,
        interactions=2,
        learning_rate=0.05,
        interaction_learning_rate=0.05,
        device=device,
        random_state=123,
    )
    ebm.fit(X_tr, y_tr, feature_names=[f"f{i}" for i in range(p)])

    r2 = ebm.score(X_te, y_te)
    assert r2 > 0.90, f"Expected R2 > 0.90 on {device}, got {r2:.4f}"

    g = ebm.explain_global()
    assert len(g["terms"]) > p
    # Ground-truth interaction (1, 2) must be detected first by FAST
    assert g["term_features"][p] == (1, 2)
    assert g["names"][p] == "f1 & f2"
    assert np.all(g["importances"] >= 0.0)

    # Exact local additivity: intercept + sum_t contrib == predict
    loc = ebm.explain_local(X_te)
    preds = ebm.predict(X_te)
    assert loc["contributions"].shape == (n_test, len(g["terms"]))
    np.testing.assert_allclose(loc["raw_scores"], preds, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(loc["intercept"] + loc["contributions"].sum(axis=1), preds, atol=1e-11)


@pytest.mark.parametrize("device", _DEVICES)
def test_ebm_classifier_binary_and_multiclass(device: str) -> None:
    rng = np.random.default_rng(7)
    n = 1200
    X = rng.normal(size=(n, 4)).astype(np.float32)
    margin = 1.8 * X[:, 0] - 1.4 * X[:, 1] + 2.0 * X[:, 0] * X[:, 2]

    # Binary with non-standard string labels
    y_bin = np.where(margin > 0.0, "pos", "neg")
    clf_bin = flc.EBMClassifier(
        outer_bags=3,
        max_rounds=200,
        max_interaction_rounds=150,
        interactions=1,
        learning_rate=0.05,
        device=device,
        random_state=7,
    ).fit(X, y_bin)
    probs = clf_bin.predict_proba(X)
    assert probs.shape == (n, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    assert clf_bin.score(X, y_bin) > 0.90
    loc = clf_bin.explain_local(X[:20])
    np.testing.assert_allclose(loc["raw_scores"], clf_bin.decision_function(X[:20]), atol=1e-11)

    # Multiclass with 3 integer classes
    y_mc = np.where(margin > 1.0, 20, np.where(margin > -0.8, 10, 0))
    clf_mc = flc.EBMClassifier(
        outer_bags=3,
        max_rounds=200,
        max_interaction_rounds=100,
        interactions=1,
        learning_rate=0.06,
        device=device,
        random_state=9,
    ).fit(X, y_mc)
    probs_mc = clf_mc.predict_proba(X)
    assert probs_mc.shape == (n, 3)
    np.testing.assert_allclose(probs_mc.sum(axis=1), 1.0, atol=1e-12)
    assert clf_mc.score(X, y_mc) > 0.88
    assert set(np.unique(clf_mc.predict(X))).issubset({0, 10, 20})
    loc_mc = clf_mc.explain_local(X[:15])
    assert loc_mc["contributions"].shape[0] == 15
    assert loc_mc["contributions"].shape[2] == 3
    np.testing.assert_allclose(loc_mc["raw_scores"], clf_mc.decision_function(X[:15]), atol=1e-11)


@pytest.mark.parametrize("device", _DEVICES)
def test_ebm_monotone_categorical_missing_and_serialization(device: str) -> None:
    rng = np.random.default_rng(101)
    n = 900
    X = np.column_stack(
        [
            rng.uniform(-2.0, 2.0, size=n),
            rng.uniform(-2.0, 2.0, size=n),
            rng.integers(0, 6, size=n),
        ]
    ).astype(np.float32)
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + np.where(X[:, 2] == 3, 2.5, -0.5)
    X[::19, 0] = np.nan
    w = rng.uniform(0.5, 2.0, size=n)

    ebm = flc.EBMRegressor(
        outer_bags=3,
        max_rounds=200,
        interactions=2,
        categorical_features=[2],
        monotone_constraints=[1, -1, 0],
        learning_rate=0.05,
        device=device,
        random_state=17,
    ).fit(X, y, sample_weight=w)

    g = ebm.explain_global()
    # Monotone +1 on feature 0 (excluding trailing missing bin)
    s0 = g["terms"][0]["scores"][:-1]
    assert np.all(np.diff(s0) >= -1e-12)
    # Monotone -1 on feature 1
    s1 = g["terms"][1]["scores"][:-1]
    assert np.all(np.diff(s1) <= 1e-12)

    preds = ebm.predict(X)
    # Pickle round-trip
    restored = pickle.loads(pickle.dumps(ebm))
    np.testing.assert_allclose(restored.predict(X), preds, atol=0.0, rtol=0.0)

    # File save/load round-trip
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "ebm_model.bin"
        ebm.save_model(path)
        loaded = flc.EBMRegressor.load_model(path, device=device)
        np.testing.assert_allclose(loaded.predict(X), preds, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not _RUN_CUDA, reason="CUDA tests require TASK=cuda")
def test_ebm_cpu_cuda_parity() -> None:
    rng = np.random.default_rng(55)
    n, p = 1000, 5
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[::17, 1] = np.nan
    X[:, 3] = rng.integers(0, 5, size=n).astype(np.float32)
    y = 1.5 * X[:, 0] - np.nan_to_num(X[:, 1]) + 2.2 * X[:, 0] * X[:, 2] + (X[:, 3] == 2) * 1.5

    kwargs = {
        "outer_bags": 4,
        "max_rounds": 150,
        "max_interaction_rounds": 100,
        "interactions": 2,
        "learning_rate": 0.05,
        "interaction_learning_rate": 0.05,
        "categorical_features": [3],
        "random_state": 42,
    }
    m_cpu = flc.EBMRegressor(device="cpu", **kwargs).fit(X, y)
    m_gpu = flc.EBMRegressor(device="cuda", **kwargs).fit(X, y)

    assert m_cpu.term_features_ == m_gpu.term_features_
    np.testing.assert_allclose(m_cpu.predict(X), m_gpu.predict(X), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(m_gpu.predict(X, device="cpu"), m_gpu.predict(X, device="cuda"), atol=1e-12)


def test_ebm_validation_errors() -> None:
    X = np.ones((10, 2), dtype=np.float32)
    y = np.arange(10, dtype=np.float64)
    with pytest.raises(TypeError, match="outer_bags must be an integer"):
        flc.EBMRegressor(outer_bags=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_bins must be in"):
        flc.EBMRegressor(max_bins=300)
    with pytest.raises(ValueError, match="max_interaction_bins must be in"):
        flc.EBMRegressor(max_interaction_bins=64)
    with pytest.raises(ValueError, match="device must be one of"):
        flc.EBMRegressor(device="tpu")
    with pytest.raises(RuntimeError, match="not fitted yet"):
        flc.EBMRegressor(device="cpu").predict(X)
    with pytest.raises(ValueError, match="at least 2 classes"):
        flc.EBMClassifier(device="cpu").fit(X, np.zeros(10))
    # Explicit interactions with duplicate/self pair rejected
    with pytest.raises(ValueError, match="must be distinct"):
        flc.EBMRegressor(device="cpu", interactions=[(0, 0)]).fit(X, y)
    # NaN classifier labels rejected
    with pytest.raises(ValueError, match="NaN or infinite"):
        flc.EBMClassifier(device="cpu").fit(X, np.array([0.0, 1.0, np.nan] + [0.0] * 7))
    # Categorical IDs beyond exact float32 integer range rejected
    X_bigcat = np.array([[16777216, 0], [16777217, 1]], dtype=np.int64)
    with pytest.raises(ValueError, match="exact float32"):
        flc.EBMRegressor(device="cpu", categorical_features=[0]).fit(X_bigcat, np.array([0.0, 1.0]))
    # Explicit interaction on monotone feature rejected
    with pytest.raises(flc.basic.FalcataError, match="monotone-constrained"):
        flc.EBMRegressor(device="cpu", monotone_constraints=[1, 0], interactions=[(0, 1)]).fit(X, y)


def test_ebm_native_file_preserves_classes_feature_names_and_concurrent_refit() -> None:
    rng = np.random.default_rng(123)
    X_bin = rng.normal(size=(120, 3)).astype(np.float32)
    y_bin = np.where(X_bin[:, 0] + X_bin[:, 1] > 0.0, "pos", "neg")
    X_mc = rng.normal(size=(120, 3)).astype(np.float32)
    y_mc = np.where(X_mc[:, 0] > 0.5, 20, np.where(X_mc[:, 0] < -0.5, 0, 10))

    clf = flc.EBMClassifier(
        device="cpu", outer_bags=2, max_rounds=40, interactions=0, learning_rate=0.1, random_state=1
    ).fit(X_bin, y_bin, feature_names=["alpha", "beta", "gamma"])

    # Native save_model / load_model preserves string classes and feature names
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "clf_str.bin"
        clf.save_model(p)
        loaded = flc.EBMClassifier.load_model(p, device="cpu")
        assert loaded.feature_names_in_ == ["alpha", "beta", "gamma"]
        np.testing.assert_array_equal(loaded.classes_, np.array(["neg", "pos"]))
        np.testing.assert_array_equal(loaded.predict(X_bin), clf.predict(X_bin))
        assert loaded.score(X_bin, y_bin) == clf.score(X_bin, y_bin)

    # Concurrent predict/pickle during binary <-> 3-class refit must never corrupt memory
    errors: list[BaseException] = []
    stop = threading.Event()

    def reader() -> None:
        while not stop.is_set():
            try:
                preds = clf.predict(X_bin[:16])
                probs = clf.predict_proba(X_bin[:16])
                assert preds.shape == (16,)
                assert probs.shape[0] == 16
                assert probs.shape[1] in (2, 3)
                _ = pickle.loads(pickle.dumps(clf))
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                return

    threads = [threading.Thread(target=reader) for _ in range(3)]
    for t in threads:
        t.start()
    for i in range(6):
        if i % 2 == 0:
            clf.fit(X_mc, y_mc, feature_names=["a", "b", "c"])
        else:
            clf.fit(X_bin, y_bin, feature_names=["x", "y", "z"])
    stop.set()
    for t in threads:
        t.join()
    assert not errors, f"Concurrent refit/predict raised: {errors}"


@pytest.mark.parametrize("device", _DEVICES)
def test_ebm_regressor_target_scale_invariance(device: str) -> None:
    """Issue #1494: EBMRegressor must be scale-invariant across tiny and huge targets."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 5))
    y = X[:, 0] + X[:, 1] * X[:, 2] + 0.3 * rng.normal(size=1500)
    w = rng.uniform(0.5, 2.0, size=1500)

    def _r2(pred: np.ndarray) -> float:
        return float(1.0 - np.mean((pred - y) ** 2) / np.var(y))

    kw = {"interactions": 3, "device": device, "n_jobs": 2, "random_state": 42}
    ref = flc.EBMRegressor(**kw).fit(X, y)
    ref_pred = ref.predict(X)
    ref_r2 = _r2(ref_pred)
    ref_inter = sum(1 for t in ref.term_features_ if len(t) == 2)
    assert ref_r2 > 0.85
    assert ref_inter == 3

    for scale in (1e8, 1e4, 1e-4, 1e-6, 1e-8, 1e-12, 1e-24):
        ebm = flc.EBMRegressor(**kw).fit(X, y * scale)
        pred_scaled = ebm.predict(X) / scale
        n_inter = sum(1 for t in ebm.term_features_ if len(t) == 2)
        assert n_inter == ref_inter, f"device={device} scale={scale:g}: got {n_inter} interactions"
        if device == "cpu":
            assert _r2(pred_scaled) == pytest.approx(ref_r2, abs=1e-10)
            np.testing.assert_allclose(pred_scaled, ref_pred, atol=1e-10, rtol=1e-10)
        else:
            # FP32 shared-histogram atomics can flip an occasional near-tied split across runs;
            # verify R2, interaction selection, and correlation without flakiness.
            assert _r2(pred_scaled) == pytest.approx(ref_r2, abs=5e-3)
            corr = float(np.corrcoef(pred_scaled, ref_pred)[0, 1])
            assert corr > 0.999, f"cuda scale={scale:g}: corr={corr}"

        # Also verify early_stopping_rounds=0 at tiny scale (tests split gain + FAST interactions).
        if scale in (1e-8, 1e-12):
            ebm_no_stop = flc.EBMRegressor(early_stopping_rounds=0, max_rounds=300, **kw).fit(
                X, y * scale, sample_weight=w
            )
            assert _r2(ebm_no_stop.predict(X) / scale) > 0.85
            assert sum(1 for t in ebm_no_stop.term_features_ if len(t) == 2) == 3

    # Truly constant targets at any scale must still yield a constant model with zero interactions.
    for const_val in (0.0, 1e-12, 1.0, 1e6 + 0.1, 1e8):
        ebm_const = flc.EBMRegressor(interactions=3, device=device, n_jobs=2, random_state=42, l2_reg=0.0).fit(
            X, np.full(len(X), const_val)
        )
        preds = ebm_const.predict(X)
        assert sum(1 for t in ebm_const.term_features_ if len(t) == 2) == 0
        assert np.std(preds) <= 1e-12 * max(1.0, abs(const_val))
