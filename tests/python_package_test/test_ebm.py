# coding: utf-8
"""Unit tests for native CPU/CUDA Explainable Boosting Machine (EBMRegressor / EBMClassifier)."""

import os
import pickle
import tempfile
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
def test_ebm_cpu_cuda_exact_parity() -> None:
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
