# coding: utf-8
"""CPU unit, structural invariant, numerical stability, and lifecycle tests for IsolationForest (#916)."""

import copy
import pickle
import warnings

import numpy as np
import pytest

import falcata as flc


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
def test_isolation_forest_cpu_constant_and_all_missing_exact_half(split_axis):
    """Constant, all-NaN, and all-Inf tables cannot split and must score exactly 0.5 and predict +1."""
    for n in (3, 4, 8, 100):
        for X in (
            np.ones((n, 2), dtype=np.float32),
            np.full((n, 2), np.nan, dtype=np.float32),
            np.full((n, 2), np.inf, dtype=np.float32),
        ):
            clf = flc.IsolationForest(
                n_estimators=50,
                max_samples=n,
                split_axis=split_axis,
                device_type="cpu",
                seed=7,
            ).fit(X)
            scores = clf.score_anomaly(X)
            preds = clf.predict(X)
            np.testing.assert_allclose(scores, 0.5, atol=1e-15, rtol=0.0)
            assert np.all(preds == 1)


@pytest.mark.parametrize("split_axis", ["axis_aligned", "sparse_oblique"])
def test_isolation_forest_cpu_min_samples_leaf_strict(split_axis):
    """When n < 2 * min_samples_leaf, no split is legal and root must remain an unsplit leaf (score == 0.5)."""
    X = np.arange(5, dtype=np.float32).reshape(-1, 1)
    clf = flc.IsolationForest(
        n_estimators=20,
        max_samples=5,
        min_samples_leaf=4,
        split_axis=split_axis,
        device_type="cpu",
        seed=42,
    ).fit(X)
    scores = clf.score_anomaly(X)
    np.testing.assert_allclose(scores, 0.5, atol=1e-15, rtol=0.0)

    # At exact boundary n == 2 * min_samples_leaf, splitting IS possible.
    X8 = np.arange(8, dtype=np.float32).reshape(-1, 1)
    clf8 = flc.IsolationForest(
        n_estimators=30,
        max_samples=8,
        min_samples_leaf=4,
        split_axis=split_axis,
        device_type="cpu",
        seed=42,
    ).fit(X8)
    s8 = clf8.score_anomaly(X8)
    assert np.all(np.isfinite(s8))
    assert np.all((s8 > 0.0) & (s8 <= 1.0))


def test_isolation_forest_cpu_extreme_scales_and_cancellation():
    """Verify numerical stability across +/-3e38, 1e-9 tiny scale, and 1e9 + 64 large offset."""
    # 1. +/-3e38 range (float32 subtraction would overflow to inf)
    X_huge = np.array([[-3.0e38], [-1.0e38], [0.0], [1.0e38], [3.0e38]], dtype=np.float32)
    for axis in ("axis_aligned", "sparse_oblique"):
        clf = flc.IsolationForest(n_estimators=40, max_samples=5, split_axis=axis, device_type="cpu", seed=1).fit(
            X_huge
        )
        s = clf.score_anomaly(X_huge)
        assert np.all(np.isfinite(s))
        assert np.all((s > 0.0) & (s <= 1.0))

    # 2. Tiny scale 1e-9 (absolute variance threshold 1e-12 would discard this feature)
    X_tiny = (np.arange(100, dtype=np.float32).reshape(-1, 1) * 1e-9).astype(np.float32)
    X_tiny[0, 0] = 1e-5  # clear outlier at tiny scale
    clf_tiny = flc.IsolationForest(
        n_estimators=100, max_samples=100, split_axis="sparse_oblique", device_type="cpu", seed=11
    ).fit(X_tiny)
    s_tiny = clf_tiny.score_anomaly(X_tiny)
    assert s_tiny[0] > np.median(s_tiny) + 0.1

    # 3. Large offset 1e9 with small perturbation +64 (E[x^2] - E[x]^2 cancels to 0)
    X_off = np.full((256, 1), 1e9, dtype=np.float32)
    X_off[0, 0] = np.float32(1e9 + 64.0)
    clf_off = flc.IsolationForest(
        n_estimators=100, max_samples=256, split_axis="sparse_oblique", device_type="cpu", seed=12
    ).fit(X_off)
    s_off = clf_off.score_anomaly(X_off)
    assert s_off[0] > np.median(s_off) + 0.15


def test_isolation_forest_cpu_inf_outliers_are_anomalous():
    """+/-Inf values must be ordered as extremes (not routed as missing NaN)."""
    rng = np.random.default_rng(17)
    X = rng.normal(0.0, 1.0, size=(300, 3)).astype(np.float32)
    X[0, 0] = np.inf
    X[1, 0] = -np.inf
    for axis in ("axis_aligned", "sparse_oblique"):
        clf = flc.IsolationForest(n_estimators=150, max_samples=256, split_axis=axis, device_type="cpu", seed=5).fit(X)
        s = clf.score_anomaly(X)
        assert np.all(np.isfinite(s))
        assert s[0] > np.median(s)
        assert s[1] > np.median(s)


def test_isolation_forest_cpu_sparse_informative_column_not_missed():
    """With 1 informative column and 1 constant column (seed=6), axis-aligned must never prematurely give up."""
    X = np.column_stack([np.zeros(100, dtype=np.float32), np.arange(100, dtype=np.float32)])
    clf = flc.IsolationForest(
        n_estimators=10, max_samples=100, split_axis="axis_aligned", device_type="cpu", seed=6
    ).fit(X)
    s = clf.score_anomaly(X)
    assert not np.allclose(s, 0.5)


def test_isolation_forest_cpu_without_replacement_near_full_and_oblique_full_k():
    """Near-full subsampling (nrow=257, psi=256) and oblique k=ncol=8 must work cleanly with strong AUC."""
    rng = np.random.default_rng(33)
    X_in = rng.normal(size=(240, 8)).astype(np.float32)
    X_out = rng.uniform(-7.0, 7.0, size=(17, 8)).astype(np.float32)
    X = np.vstack([X_in, X_out])  # nrow=257
    y = np.concatenate([np.zeros(240, dtype=np.int32), np.ones(17, dtype=np.int32)])

    for axis in ("axis_aligned", "sparse_oblique"):
        clf = flc.IsolationForest(
            n_estimators=150,
            max_samples=256,
            split_axis=axis,
            oblique_num_features=8 if axis == "sparse_oblique" else None,
            contamination=0.05,
            device_type="cpu",
            seed=42,
        ).fit(X)
        s = clf.score_anomaly(X)
        assert _roc_auc_tie_aware(y, s) > 0.95


def test_isolation_forest_cpu_layout_copy_pickle_atomic_refit_and_validation():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4)).astype(np.float32)

    # Validation guards
    with pytest.raises(ValueError, match="Unknown split_axis"):
        flc.IsolationForest(split_axis="invalid")
    with pytest.raises(ValueError, match="split_axis must be a string"):
        flc.IsolationForest(split_axis=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="device_type must be a string"):
        flc.IsolationForest(device_type=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="contamination"):
        flc.IsolationForest(contamination=0.8)
    with pytest.raises(ValueError, match="max_samples"):
        flc.IsolationForest(max_samples=1 << 32)
    with pytest.raises(ValueError, match="max_depth"):
        flc.IsolationForest(max_depth=31)
    with pytest.raises(ValueError, match="oblique_num_features"):
        flc.IsolationForest(split_axis="sparse_oblique", oblique_num_features=9)
    with pytest.raises(ValueError, match="gpu_device_id"):
        flc.IsolationForest(gpu_device_id=-1)
    with pytest.raises(TypeError, match="n_estimators"):
        flc.IsolationForest(n_estimators=2.9)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="not fitted"):
        flc.IsolationForest(device_type="cpu").score_anomaly(X)

    clf = flc.IsolationForest(n_estimators=20, max_samples=32, device_type="cpu", seed=1).fit(X)
    s_ref = clf.score_anomaly(X)

    # Copy / deepcopy / pickle must fail cleanly rather than double-freeing native handle.
    with pytest.raises(TypeError, match="shallow copying"):
        copy.copy(clf)
    with pytest.raises(TypeError, match="deep copying"):
        copy.deepcopy(clf)
    with pytest.raises(TypeError, match="pickling"):
        pickle.dumps(clf)

    # Failed refit must preserve existing fitted handle and predictions atomically.
    with pytest.raises(flc.basic.FalcataError, match="nrow >= 2"):
        clf.fit(X[:1])
    np.testing.assert_allclose(clf.score_anomaly(X), s_ref, atol=0.0, rtol=0.0)

    # Empty scoring succeeds and returns empty float64 array.
    empty_s = clf.score_anomaly(np.empty((0, 4), dtype=np.float32))
    assert empty_s.shape == (0,)
    assert empty_s.dtype == np.float64

    # Feature count mismatch
    with pytest.raises(flc.basic.FalcataError, match="feature count mismatch"):
        clf.score_anomaly(np.zeros((5, 5), dtype=np.float32))

    # Non-contiguous / Fortran / unaligned / float64 overflow warning / complex rejection
    X_f = np.asfortranarray(X)
    np.testing.assert_allclose(clf.score_anomaly(X_f), s_ref, atol=0.0, rtol=0.0)

    buf = bytearray(X.nbytes + 4)
    X_unaligned = np.ndarray(X.shape, dtype=np.float32, buffer=buf, offset=1)
    X_unaligned[:] = X
    np.testing.assert_allclose(clf.score_anomaly(X_unaligned), s_ref, atol=0.0, rtol=0.0)

    with pytest.raises(TypeError, match="complex"):
        clf.score_anomaly(X.astype(np.complex64))

    X_f64_big = X.astype(np.float64)
    X_f64_big[0, 0] = 1e100
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s_big = clf.score_anomaly(X_f64_big)
        assert np.all(np.isfinite(s_big))
        assert any("float32 range" in str(item.message) for item in w)

    # Explicit idempotent close()
    clf.close()
    clf.close()
    with pytest.raises(RuntimeError, match="not fitted"):
        clf.score_anomaly(X)
