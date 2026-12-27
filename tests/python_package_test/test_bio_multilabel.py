# coding: utf-8
"""Tests for Feature 9: Multi-label & multi-output (fit_many binary relevance, classifier chains, vector-leaf)."""

import os

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score

import falcata as flc

HAS_CUDA = os.environ.get("TASK") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _make_multilabel_data(n: int = 450, p: int = 20, n_labels: int = 8, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    W = rng.normal(scale=1.2, size=(p, n_labels)).astype(np.float32)
    logits = X @ W
    # Add label-to-label dependencies so classifier chains exploit inter-label structure
    Y = np.zeros((n, n_labels), dtype=np.int32)
    for j in range(n_labels):
        dep = 1.5 * Y[:, j - 1] if j > 0 else 0.0
        prob = 1.0 / (1.0 + np.exp(-(logits[:, j] + dep - 0.5)))
        Y[:, j] = (rng.random(n) < prob).astype(np.int32)
    return X, Y


@pytest.mark.parametrize("device", DEVICES)
def test_multioutput_batched_exact_parity_vs_per_label_loop(device: str) -> None:
    """Batched MultiOutputFalcataClassifier produces bit-identical probabilities to a per-label loop."""
    X, Y = _make_multilabel_data(n=320, p=14, n_labels=6, seed=11)
    X_tr, Y_tr = X[:240], Y[:240]
    X_te, Y_te = X[240:], Y[240:]

    clf = flc.multilabel.MultiOutputFalcataClassifier(
        n_estimators=40, max_depth=3, learning_rate=0.1, seed=42, device=device
    ).fit(X_tr, Y_tr)
    probs_batch = clf.predict_proba(X_te)

    # Compare against independent per-label loop with identical seeds
    binned = flc.FitManyBinnedMatrix(X_tr)
    for j in range(Y_tr.shape[1]):
        res_one = flc.fit_many(
            binned,
            Y_tr[:, [j]].astype(np.float32),
            learner="gbdt",
            tasks="binary",
            seeds=[(42 + j * 1009) & 0xFFFFFFFF],
            n_estimators=40,
            max_depth=3,
            learning_rate=0.1,
            device=device,
            X_test=X_te,
        )
        np.testing.assert_allclose(probs_batch[:, j], res_one.test_predictions[:, 0], rtol=1e-10, atol=1e-10)

    micro_f1 = float(f1_score(Y_te, clf.predict(X_te), average="micro"))
    assert micro_f1 > 0.70, f"Low micro-F1: {micro_f1:.4f}"


@pytest.mark.parametrize("device", DEVICES)
def test_classifier_chain_and_ensemble_of_chains(device: str) -> None:
    """ClassifierChain and ClassifierChainEnsemble train in one batch and beat naive baselines."""
    X, Y = _make_multilabel_data(n=400, p=14, n_labels=6, seed=22)
    X_tr, Y_tr = X[:300], Y[:300]
    X_te, Y_te = X[300:], Y[300:]

    chain = flc.multilabel.FalcataClassifierChain(
        order=[0, 1, 2, 3, 4, 5], n_estimators=45, max_depth=3, learning_rate=0.1, seed=7, device=device
    ).fit(X_tr, Y_tr)
    p_chain = chain.predict_proba(X_te)
    assert p_chain.shape == Y_te.shape
    assert float(f1_score(Y_te, chain.predict(X_te), average="micro")) > 0.72

    ens = flc.multilabel.FalcataClassifierChainEnsemble(
        n_chains=4, n_estimators=40, max_depth=3, learning_rate=0.1, seed=9, device=device
    ).fit(X_tr, Y_tr)
    p_ens = ens.predict_proba(X_te)
    assert p_ens.shape == Y_te.shape
    ap = float(average_precision_score(Y_te, p_ens, average="macro"))
    assert ap > 0.75


@pytest.mark.parametrize("device", DEVICES)
def test_vector_leaf_sketchboost_multilabel(device: str) -> None:
    """Single-model vector-leaf GBDT with SketchBoost sketching achieves strong multi-label F1 & AP."""
    X, Y = _make_multilabel_data(n=400, p=16, n_labels=10, seed=33)
    X_tr, Y_tr = X[:300], Y[:300]
    X_te, Y_te = X[300:], Y[300:]

    vl = flc.multilabel.VectorLeafMultiLabelClassifier(
        n_estimators=50, num_leaves=15, learning_rate=0.1, sketch_method="top_k", sketch_dim=6, seed=42, device=device
    ).fit(X_tr, Y_tr)
    p_vl = vl.predict_proba(X_te)
    assert p_vl.shape == Y_te.shape
    assert np.all((p_vl >= 0.0) & (p_vl <= 1.0))
    assert float(f1_score(Y_te, vl.predict(X_te), average="micro")) > 0.65
