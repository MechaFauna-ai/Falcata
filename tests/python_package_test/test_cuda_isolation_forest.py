# coding: utf-8
"""CUDA parity, concurrency, chunking, and accuracy tests for IsolationForest (#916)."""

import concurrent.futures
import os

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK") != "cuda",
    reason="CUDA tests require TASK=cuda",
)


def _roc_auc_tie_aware(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Tie-aware ROC AUC compatible with NumPy 1.x and 2.x."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    distinct = np.nonzero(np.diff(s_sorted))[0]
    threshold_idxs = np.r_[distinct, y_sorted.size - 1]
    tps = np.cumsum(y_sorted == 1)[threshold_idxs].astype(np.float64)
    fps = np.cumsum(y_sorted == 0)[threshold_idxs].astype(np.float64)
    tps = np.r_[0.0, tps]
    fps = np.r_[0.0, fps]
    n_pos = max(float(tps[-1]), 1.0)
    n_neg = max(float(fps[-1]), 1.0)
    tpr = tps / n_pos
    fpr = fps / n_neg
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))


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
    # Explicit non-contracted double arithmetic guarantees strict CPU/CUDA parity!
    np.testing.assert_allclose(s_cpu, s_gpu, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(s_gpu, s_gpu_on_cpu, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(s_cpu, s_cpu_on_gpu, atol=1e-12, rtol=1e-12)

    auc = _roc_auc_tie_aware(y, s_gpu)
    assert auc > 0.97, f"Expected AUC > 0.97 on Gaussian+uniform outliers ({split_axis}), got {auc:.4f}"


def test_isolation_forest_fma_boundary_counterexamples_match_exactly():
    """Verify non-contracted arithmetic eliminates CPU/CUDA FMA split-boundary divergence."""
    X_axis = np.array([[-1.0], [1.133810043334961], [2.0]], dtype=np.float32)
    s_cpu = (
        flc.IsolationForest(n_estimators=10, max_samples=3, max_depth=1, device_type="cpu", seed=1)
        .fit(X_axis)
        .score_anomaly(X_axis)
    )
    s_gpu = (
        flc.IsolationForest(n_estimators=10, max_samples=3, max_depth=1, device_type="cuda", seed=1)
        .fit(X_axis)
        .score_anomaly(X_axis)
    )
    np.testing.assert_allclose(s_cpu, s_gpu, atol=1e-14, rtol=1e-14)

    X_obl = np.array([[-1.0, -1.0], [1.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    q = np.array([[0.7557536363601685, -1.0]], dtype=np.float32)
    m_cpu = flc.IsolationForest(
        n_estimators=20, max_samples=3, split_axis="sparse_oblique", device_type="cpu", seed=42
    ).fit(X_obl)
    np.testing.assert_allclose(
        m_cpu.score_anomaly(q, device_type="cpu"),
        m_cpu.score_anomaly(q, device_type="cuda"),
        atol=1e-14,
        rtol=1e-14,
    )


def test_isolation_forest_cuda_compact_upload_and_chunk_boundaries():
    """Verify compact sample-row gather path (nrow > num_trees * psi) and 65,536 scoring chunk boundary."""
    rng = np.random.default_rng(2026)
    X = rng.normal(size=(65537, 4)).astype(np.float32)
    # 10 * 256 = 2560 < 65537 -> exercises compact host-gathered upload on CUDA!
    m_cpu = flc.IsolationForest(n_estimators=10, max_samples=256, device_type="cpu", seed=9).fit(X)
    m_gpu = flc.IsolationForest(n_estimators=10, max_samples=256, device_type="cuda", seed=9).fit(X)
    for n in (0, 1, 65535, 65536, 65537):
        sc = m_cpu.score_anomaly(X[:n])
        sg = m_gpu.score_anomaly(X[:n])
        np.testing.assert_allclose(sc, sg, atol=1e-12, rtol=1e-12)


def test_isolation_forest_concurrent_cross_device_scoring():
    """Simultaneous first-time lazy host/device sync across Python threads must be race-free."""
    rng = np.random.default_rng(55)
    X = rng.normal(size=(500, 6)).astype(np.float32)
    m_gpu = flc.IsolationForest(
        n_estimators=40, max_samples=128, split_axis="sparse_oblique", device_type="cuda", seed=3
    ).fit(X)
    m_cpu = flc.IsolationForest(
        n_estimators=40, max_samples=128, split_axis="sparse_oblique", device_type="cpu", seed=3
    ).fit(X)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs_cpu = [ex.submit(m_gpu.score_anomaly, X, "cpu") for _ in range(8)]
        futs_gpu = [ex.submit(m_cpu.score_anomaly, X, "cuda") for _ in range(8)]
        res_cpu = [f.result() for f in futs_cpu]
        res_gpu = [f.result() for f in futs_gpu]

    for arr in res_cpu[1:]:
        np.testing.assert_allclose(arr, res_cpu[0], atol=1e-14, rtol=1e-14)
    for arr in res_gpu[1:]:
        np.testing.assert_allclose(arr, res_gpu[0], atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(res_cpu[0], res_gpu[0], atol=1e-12, rtol=1e-12)


def test_isolation_forest_oblique_beats_axis_aligned_on_diagonal_outliers():
    """On tightly correlated 2D inliers with off-diagonal outliers inside the bounding box,
    sparse-oblique isolation cleanly separates outliers that axis-aligned splits miss."""
    rng = np.random.default_rng(7)
    n_in = 3000
    t = rng.normal(0.0, 1.5, size=n_in)
    X_in = np.column_stack([t + rng.normal(0, 0.15, n_in), t + rng.normal(0, 0.15, n_in)]).astype(np.float32)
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

    auc_axis = _roc_auc_tie_aware(y, s_axis)
    auc_obl = _roc_auc_tie_aware(y, s_obl)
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
    assert np.mean(preds[:20] == -1) >= 0.85
