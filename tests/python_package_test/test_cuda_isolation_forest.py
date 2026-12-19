# coding: utf-8
"""Parity, accuracy, and validation tests for CPU/CUDA IsolationForest (#916)."""

import os

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK") != "cuda",
    reason="CUDA tests require TASK=cuda",
)


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores)
    y_sorted = y_true[order]
    n_pos = int(np.sum(y_sorted == 1))
    n_neg = len(y_sorted) - n_pos
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = tps / max(n_pos, 1)
    fpr = fps / max(n_neg, 1)
    return float(np.trapezoid(tpr, fpr))


@pytest.mark.parametrize("split_axis", ["axis_aligned", "sparse_oblique"])
def test_isolation_forest_cpu_cuda_exact_parity(split_axis):
    rng = np.random.default_rng(42)
    X_in = rng.normal(0.0, 1.0, size=(2000, 10)).astype(np.float32)
    X_out = rng.uniform(-6.0, 6.0, size=(100, 10)).astype(np.float32)
    X = np.vstack([X_in, X_out])
    y = np.concatenate([np.zeros(2000, dtype=np.int32), np.ones(100, dtype=np.int32)])

    if_cpu = flc.IsolationForest(
        n_estimators=200,
        max_samples=256,
        split_axis=split_axis,
        device_type="cpu",
        seed=123,
    ).fit(X)
    if_gpu = flc.IsolationForest(
        n_estimators=200,
        max_samples=256,
        split_axis=split_axis,
        device_type="cuda",
        seed=123,
    ).fit(X)

    s_cpu = if_cpu.score_anomaly(X)
    s_gpu = if_gpu.score_anomaly(X)
    # Cross-device scoring interoperability
    s_gpu_on_cpu = if_gpu.score_anomaly(X, device_type="cpu")
    s_cpu_on_gpu = if_cpu.score_anomaly(X, device_type="cuda")

    assert np.all(np.isfinite(s_gpu))
    assert np.all((s_gpu > 0.0) & (s_gpu <= 1.0))
    # Identical Philox4x32-10 tree growth on CPU and GPU!
    np.testing.assert_allclose(s_cpu, s_gpu, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(s_gpu, s_gpu_on_cpu, atol=1e-12)
    np.testing.assert_allclose(s_cpu, s_cpu_on_gpu, atol=1e-12)

    auc = _roc_auc(y, s_gpu)
    assert auc > 0.97, f"Expected AUC > 0.97 on Gaussian+uniform outliers ({split_axis}), got {auc:.4f}"


def test_isolation_forest_oblique_beats_axis_aligned_on_diagonal_outliers():
    """On tightly correlated 2D inliers with off-diagonal outliers inside the bounding box,
    sparse-oblique isolation cleanly separates outliers that axis-aligned splits miss."""
    rng = np.random.default_rng(7)
    n_in = 3000
    t = rng.normal(0.0, 1.5, size=n_in)
    X_in = np.column_stack([t + rng.normal(0, 0.15, n_in), t + rng.normal(0, 0.15, n_in)]).astype(np.float32)
    # Outliers sit along the anti-diagonal (-x, +x), squarely inside the marginal [min, max] box!
    u = rng.uniform(0.6, 1.5, size=80)
    signs = rng.choice([-1.0, 1.0], size=80)
    X_out = np.column_stack([signs * u, -signs * u]).astype(np.float32)
    X = np.vstack([X_in, X_out])
    y = np.concatenate([np.zeros(n_in, dtype=np.int32), np.ones(80, dtype=np.int32)])

    s_axis = (
        flc.IsolationForest(n_estimators=300, max_samples=256, split_axis="axis_aligned", device_type="cuda", seed=42)
        .fit(X)
        .score_anomaly(X)
    )
    s_obl = (
        flc.IsolationForest(
            n_estimators=300,
            max_samples=256,
            split_axis="sparse_oblique",
            oblique_num_features=2,
            device_type="cuda",
            seed=42,
        )
        .fit(X)
        .score_anomaly(X)
    )

    auc_axis = _roc_auc(y, s_axis)
    auc_obl = _roc_auc(y, s_obl)
    assert auc_obl > 0.94
    assert auc_obl > auc_axis + 0.03, f"Expected oblique ({auc_obl:.4f}) to beat axis_aligned ({auc_axis:.4f})"


@pytest.mark.parametrize("split_axis", ["axis_aligned", "sparse_oblique"])
def test_isolation_forest_missing_values_and_sklearn_api(split_axis):
    rng = np.random.default_rng(99)
    X = rng.normal(size=(1000, 8)).astype(np.float32)
    X[rng.random(X.shape) < 0.08] = np.nan
    X[:20] += 8.0

    clf = flc.IsolationForest(
        n_estimators=150,
        max_samples=256,
        split_axis=split_axis,
        contamination=0.05,
        device_type="cuda",
        seed=11,
    ).fit(X)
    scores = clf.score_anomaly(X)
    samples = clf.score_samples(X)
    dec = clf.decision_function(X)
    preds = clf.predict(X)

    assert np.all(np.isfinite(scores))
    np.testing.assert_allclose(samples, -scores, atol=1e-12)
    np.testing.assert_allclose(dec, samples - clf.offset_, atol=1e-12)
    assert set(np.unique(preds)).issubset({-1, 1})
    # Almost all planted extreme outliers should be flagged as -1
    assert np.mean(preds[:20] == -1) >= 0.85


def test_isolation_forest_validation_guards():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 4)).astype(np.float32)

    with pytest.raises(ValueError, match="Unknown split_axis"):
        flc.IsolationForest(split_axis="invalid")
    with pytest.raises(ValueError, match="contamination"):
        flc.IsolationForest(contamination=0.8)
    with pytest.raises(RuntimeError, match="not fitted"):
        flc.IsolationForest().score_anomaly(X)

    clf = flc.IsolationForest(n_estimators=20, device_type="cuda").fit(X)
    with pytest.raises(flc.basic.FalcataError, match="feature count mismatch"):
        clf.score_anomaly(np.zeros((10, 5), dtype=np.float32))
