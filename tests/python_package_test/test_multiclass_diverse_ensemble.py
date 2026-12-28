# coding: utf-8
"""Tests for native C++/CUDA multiclass DiverseEnsemble, selector, and single-Booster merge (#906)."""

import os
import pickle

import numpy as np
import pytest

import falcata as flc
from falcata.ensemble import merge_boosters, select_multiclass_ensemble_weights_cv


def test_multiclass_catalog_and_native_selector():
    specs_fast = flc.default_diverse_specs(task="multiclass", preset="fast", include_oblique=True)
    specs_std = flc.default_diverse_specs(task="multiclass", preset="standard", include_oblique=True)
    assert len(specs_fast) >= 8
    assert len(specs_std) > len(specs_fast)
    assert any(s.oblique for s in specs_fast)

    rng = np.random.default_rng(123)
    n, m, c = 300, 4, 3
    y = rng.integers(0, c, size=n)
    true_logits = np.zeros((n, c), dtype=np.float64)
    true_logits[np.arange(n), y] = 2.0
    oof = np.stack(
        [
            true_logits + rng.normal(scale=0.3, size=(n, c)),
            true_logits + rng.normal(scale=0.6, size=(n, c)),
            rng.normal(scale=1.5, size=(n, c)),
            -true_logits + rng.normal(scale=0.5, size=(n, c)),
        ],
        axis=1,
    )
    fids = np.arange(n) % 5
    w, cb, alpha, cv_loss = select_multiclass_ensemble_weights_cv(oof, y, fold_ids=fids, fit_intercept=True)
    assert w.shape == (m,)
    assert cb.shape == (c,)
    assert np.all(w >= -1e-12)
    assert np.isfinite(alpha)
    assert np.isfinite(cv_loss)
    # Signal model 0 should dominate pure noise (2) and inverted (3).
    assert w[0] > w[2]
    assert w[0] > w[3]

    # Simplex mode sums to 1.0, and large common logit offsets stay cancellation-free.
    w_s, _, _, cv_s = select_multiclass_ensemble_weights_cv(oof + 1e12, y, simplex=True, fold_ids=fids)
    assert np.isclose(np.sum(w_s), 1.0, atol=1e-6)
    assert np.isfinite(cv_s)
    assert cv_s > 0.0

    # Non-integer / out-of-range labels are rejected cleanly.
    y_bad = y.astype(np.float64)
    y_bad[0] = 0.5
    with pytest.raises(flc.basic.FalcataError, match="integer"):
        select_multiclass_ensemble_weights_cv(oof, y_bad, fold_ids=fids)


def test_multiclass_merge_boosters_exact_parity():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(240, 6)).astype(np.float32)
    scores = np.column_stack([X[:, 0] + 0.5 * X[:, 1], -X[:, 0] + X[:, 2], X[:, 3] - 0.5 * X[:, 1]])
    y = np.argmax(scores, axis=1).astype(np.int32)
    ds = flc.Dataset(X, label=y).construct()
    b1 = flc.train(
        {"objective": "multiclass", "num_class": 3, "max_depth": 3, "num_leaves": 7, "verbose": -1, "seed": 1},
        ds,
        num_boost_round=15,
    )
    b2 = flc.train(
        {"objective": "multiclass", "num_class": 3, "max_depth": 4, "num_leaves": 15, "verbose": -1, "seed": 2},
        ds,
        num_boost_round=12,
    )
    ws = [0.6, 0.4]
    cb = np.array([0.25, -0.15, -0.10], dtype=np.float64)
    merged = merge_boosters([b1, b2], weights=ws, class_intercepts=cb)

    X_te = rng.normal(size=(80, 6)).astype(np.float32)
    raw_expected = ws[0] * b1.predict(X_te, raw_score=True) + ws[1] * b2.predict(X_te, raw_score=True) + cb[None, :]
    raw_got = merged.predict(X_te, raw_score=True)
    np.testing.assert_allclose(raw_got, raw_expected, rtol=1e-5, atol=1e-5)

    # Softmax probabilities should sum to 1 and match manual softmax(raw_expected).
    z = raw_expected - np.max(raw_expected, axis=1, keepdims=True)
    prob_expected = np.exp(z) / np.sum(np.exp(z), axis=1, keepdims=True)
    prob_got = merged.predict(X_te, raw_score=False)
    np.testing.assert_allclose(prob_got, prob_expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_diverse_ensemble_multiclass_end_to_end(device_type):
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")
    rng = np.random.default_rng(42)
    n = 450
    X = rng.normal(size=(n, 8)).astype(np.float32)
    logits = np.column_stack(
        [
            1.8 * X[:, 0] + 0.9 * X[:, 1],
            -1.4 * X[:, 0] + 1.5 * X[:, 2],
            1.6 * X[:, 3] - 1.1 * X[:, 1],
            -1.2 * X[:, 2] - 1.3 * X[:, 3] + 0.7 * X[:, 4],
        ]
    )
    y = np.argmax(logits + rng.normal(scale=0.35, size=logits.shape), axis=1).astype(np.int32)
    X_tr, X_te = X[:360], X[360:]
    y_tr, y_te = y[:360], y[360:]

    is_cpu = device_type == "cpu"
    de = flc.DiverseEnsemble(
        task="multiclass",
        num_class=4,
        preset="fast",
        nfold=3,
        num_boost_round=40 if is_cpu else 100,
        early_stopping_rounds=15,
        include_oblique=True,
        base_params={"num_threads": 2} if is_cpu else {},
        device_type=device_type,
        seed=42,
    ).fit(X_tr, y_tr)

    assert de.num_class_ == 4
    assert de.selection_ is not None
    assert de.selection_.n_selected >= 1
    assert de.unified_booster_ is not None
    assert de.class_intercepts_ is not None

    probs = de.predict_proba(X_te)
    assert probs.shape == (len(X_te), 4)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5, atol=1e-5)
    preds = de.predict_classes(X_te)
    assert preds.shape == (len(X_te),)
    acc = float(np.mean(preds == y_te))
    assert acc > 0.72

    # Single compiled native multiclass Booster parity + pickle round-trip.
    bst = de.to_booster()
    np.testing.assert_allclose(bst.predict(X_te), probs, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        bst.predict(X_te, raw_score=True), de.predict(X_te, raw_score=True), rtol=1e-5, atol=1e-5
    )

    restored = pickle.loads(pickle.dumps(de))
    np.testing.assert_allclose(restored.predict(X_te), probs, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("where", ["base_params", "spec"])
def test_vector_leaf_members_are_refused_before_training(where):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = np.argmax(X[:, :3], axis=1)
    vector = {"tree_mode": "vector_leaf"}
    base = {"device_type": "cpu", "verbosity": -1, "num_threads": 2}
    specs = [flc.ModelSpec("a", {}), flc.ModelSpec("b", vector if where == "spec" else {})]
    if where == "base_params":
        base.update(vector)
    ensemble = flc.DiverseEnsemble(task="multiclass", specs=specs, base_params=base, num_boost_round=2)
    with pytest.raises(flc.basic.FalcataError, match="tree_mode=vector_leaf with num_class > 1 is not supported"):
        ensemble.fit(X, y)
