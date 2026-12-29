# coding: utf-8
"""Scikit-learn estimator compliance and parity tests for Feature 11 (IsolationForest)."""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import IsolationForest as SkIsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import parametrize_with_checks

import falcata as flc

RUN_CUDA = os.environ.get("TASK") == "cuda"
DEVICES = ["cpu", "cuda"] if RUN_CUDA else ["cpu"]


def _expected_failed_checks(estimator):
    del estimator
    return {
        "check_sample_weight_equivalence_on_dense_data": "sample_weight is not used during isolation tree splits.",
        "check_sample_weight_equivalence_on_sparse_data": "sample_weight is not used during isolation tree splits.",
    }


@parametrize_with_checks(
    [flc.FalcataIsolationForest(n_estimators=20, max_samples=32, device_type="cpu", random_state=42)],
    expected_failed_checks=_expected_failed_checks,
)
def test_isolation_forest_sklearn_check_estimator(estimator, check):
    check(estimator)


@pytest.mark.parametrize("estimator", [flc.IsolationForest, flc.FalcataIsolationForest])
def test_isolation_forest_warns_that_sample_weight_is_ignored(estimator):
    X = np.random.default_rng(0).normal(size=(100, 3))
    model = estimator(n_estimators=5, random_state=0, device_type="cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain = model.fit(X).score_samples(X)
    with pytest.warns(UserWarning, match="ignores sample_weight") as caught:
        weighted = model.fit(X, sample_weight=np.arange(100)).score_samples(X)
    assert len(caught) == 1
    assert caught[0].filename == __file__
    np.testing.assert_array_equal(plain, weighted)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("max_features", [1.0, 0.6, 5])
def test_isolation_forest_max_features_bootstrap_and_parity_vs_sklearn(device, bootstrap, max_features):
    rng = np.random.default_rng(42)
    X_in = rng.normal(0.0, 1.0, size=(2500, 12)).astype(np.float32)
    X_out = rng.uniform(-6.0, 6.0, size=(125, 12)).astype(np.float32)
    X = np.vstack([X_in, X_out])
    y_true = np.concatenate([np.zeros(len(X_in)), np.ones(len(X_out))])

    sk_if = SkIsolationForest(
        n_estimators=300,
        max_samples="auto",
        max_features=max_features,
        bootstrap=bootstrap,
        contamination=0.05,
        random_state=42,
        n_jobs=-1,
    ).fit(X)
    sk_scores = sk_if.score_samples(X)
    sk_auc = roc_auc_score(y_true, -sk_scores)

    flc_if = flc.IsolationForest(
        n_estimators=300,
        max_samples="auto",
        max_features=max_features,
        bootstrap=bootstrap,
        contamination=0.05,
        random_state=42,
        device_type=device,
    ).fit(X)
    flc_scores = flc_if.score_samples(X)
    flc_auc = roc_auc_score(y_true, -flc_scores)

    assert flc_if.max_samples_ == 256
    assert flc_if.n_features_in_ == 12
    assert abs(flc_auc - sk_auc) < 0.02
    corr = float(spearmanr(flc_scores, sk_scores).statistic)
    assert corr > 0.93


@pytest.mark.skipif(not RUN_CUDA, reason="Requires TASK=cuda")
@pytest.mark.parametrize("split_axis", ["axis_aligned", "sparse_oblique"])
@pytest.mark.parametrize("bootstrap", [False, True])
def test_isolation_forest_max_features_bootstrap_cpu_cuda_exact_parity(split_axis, bootstrap):
    rng = np.random.default_rng(99)
    X = rng.normal(0.0, 1.0, size=(600, 15)).astype(np.float32)
    X[:20] += 5.0

    kw = {
        "n_estimators": 80,
        "max_samples": 0.3,
        "max_features": 0.5,
        "bootstrap": bootstrap,
        "split_axis": split_axis,
        "random_state": 99,
    }
    cpu_m = flc.IsolationForest(device_type="cpu", **kw).fit(X)
    gpu_m = flc.IsolationForest(device_type="cuda", **kw).fit(X)
    np.testing.assert_allclose(cpu_m.score_samples(X), gpu_m.score_samples(X), rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("device", DEVICES)
def test_isolation_forest_sklearn_ecosystem_pipeline_sparse_dataframe(device):
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(300, 6)).astype(np.float32)
    X[:15] += 6.0
    cols = [f"ann_{i}" for i in range(6)]
    df = pd.DataFrame(X, columns=cols)

    # Pipeline + clone + DataFrame feature_names_in_ + fit_predict
    pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "iforest",
                flc.IsolationForest(
                    n_estimators=50, max_samples="auto", contamination=0.05, device_type=device, random_state=7
                ),
            ),
        ]
    )
    pipe2 = clone(pipe)
    preds = pipe2.fit_predict(df)
    assert preds.shape == (300,)
    assert set(np.unique(preds)).issubset({-1, 1})

    m_df = flc.IsolationForest(n_estimators=30, max_samples=0.5, device_type=device, random_state=7).fit(df)
    assert list(m_df.feature_names_in_) == cols
    assert m_df.max_samples_ == 150

    # Sparse CSR input works seamlessly
    X_csr = sp.csr_matrix(X)
    m_sp = flc.IsolationForest(n_estimators=30, max_samples=64, device_type=device, random_state=7).fit(X_csr)
    np.testing.assert_allclose(m_sp.score_samples(X_csr), m_sp.score_samples(X), rtol=0.0, atol=1e-15)
