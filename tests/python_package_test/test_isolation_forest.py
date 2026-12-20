# coding: utf-8
"""CPU unit, structural invariant, numerical stability, and lifecycle tests for IsolationForest (#916)."""

import copy
import ctypes
import pickle
import struct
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

    # Shallow copy must fail cleanly; deepcopy and pickle produce independent native handles.
    with pytest.raises(TypeError, match="shallow copying"):
        copy.copy(clf)
    clf_deep = copy.deepcopy(clf)
    clf_pkl = pickle.loads(pickle.dumps(clf))
    np.testing.assert_allclose(clf_deep.score_anomaly(X), s_ref, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(clf_pkl.score_anomaly(X), s_ref, atol=0.0, rtol=0.0)
    clf_deep.close()
    clf_pkl.close()
    # Closing clones must not affect the original handle.
    np.testing.assert_allclose(clf.score_anomaly(X), s_ref, atol=0.0, rtol=0.0)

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


@pytest.mark.parametrize("split_axis", ["axis_aligned", "sparse_oblique"])
@pytest.mark.parametrize("contamination", ["auto", 0.08])
def test_isolation_forest_native_flif_serialization_roundtrip(split_axis, contamination, tmp_path):
    """Native FLIF save_model/load_model, model_to_bytes/from_bytes, and pickle preserve exact scores & offset."""
    rng = np.random.default_rng(101)
    X = rng.normal(size=(400, 7)).astype(np.float32)
    X[rng.random(X.shape) < 0.05] = np.nan
    X[:15] += 5.0

    clf = flc.IsolationForest(
        n_estimators=40,
        max_samples=128,
        max_depth=10,
        min_samples_leaf=2,
        split_axis=split_axis,
        oblique_num_features=3 if split_axis == "sparse_oblique" else None,
        contamination=contamination,
        device_type="cpu",
        seed=9876543210123,
    ).fit(X)
    s_ref = clf.score_anomaly(X)
    dec_ref = clf.decision_function(X)
    pred_ref = clf.predict(X)

    # File roundtrip
    model_path = tmp_path / f"iforest_{split_axis}.flif"
    clf.save_model(model_path)
    loaded_file = flc.IsolationForest.load_model(model_path, device_type="cpu")
    assert loaded_file.n_estimators == clf.n_estimators
    assert loaded_file.max_samples == clf.max_samples
    assert loaded_file.max_depth == clf.max_depth
    assert loaded_file.min_samples_leaf == clf.min_samples_leaf
    assert loaded_file.split_axis == clf.split_axis
    assert loaded_file.oblique_num_features == clf.oblique_num_features
    assert loaded_file.n_features_in_ == clf.n_features_in_
    assert loaded_file.seed == clf.seed
    assert loaded_file.offset_ == pytest.approx(clf.offset_, rel=0.0, abs=0.0)
    np.testing.assert_array_equal(loaded_file.score_anomaly(X), s_ref)
    np.testing.assert_array_equal(loaded_file.decision_function(X), dec_ref)
    np.testing.assert_array_equal(loaded_file.predict(X), pred_ref)

    # Bytes roundtrip
    blob = clf.model_to_bytes()
    assert blob[:4] == b"FLIF"
    loaded_bytes = flc.IsolationForest.from_bytes(blob, device_type="cpu")
    np.testing.assert_array_equal(loaded_bytes.score_anomaly(X), s_ref)
    np.testing.assert_array_equal(loaded_bytes.decision_function(X), dec_ref)

    # Unfitted pickle & deepcopy roundtrip
    unfitted = flc.IsolationForest(n_estimators=15, split_axis=split_axis, device_type="cpu", seed=7)
    unfitted_pkl = pickle.loads(pickle.dumps(unfitted))
    assert unfitted_pkl.n_estimators == 15
    assert unfitted_pkl.n_features_in_ is None
    with pytest.raises(RuntimeError, match="not fitted"):
        unfitted_pkl.save_model(tmp_path / "nope.flif")
    with pytest.raises(RuntimeError, match="not fitted"):
        unfitted_pkl.model_to_bytes()


def test_isolation_forest_flif_rejects_corrupt_and_cyclic_payloads():
    """Untrusted FLIF buffers (bad magic, version, flags, truncated, trailing, cycle, OOB feature, NaN) fail cleanly."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(80, 4)).astype(np.float32)
    clf = flc.IsolationForest(n_estimators=3, max_samples=16, max_depth=4, device_type="cpu", seed=1).fit(X)
    raw = bytearray(clf.model_to_bytes())

    # Empty & truncated
    with pytest.raises(flc.basic.FalcataError, match="truncated"):
        flc.IsolationForest.from_bytes(b"")
    with pytest.raises(flc.basic.FalcataError, match="corrupt buffer length"):
        flc.IsolationForest.from_bytes(bytes(raw[:-1]))
    # Trailing garbage
    with pytest.raises(flc.basic.FalcataError, match="corrupt buffer length"):
        flc.IsolationForest.from_bytes(bytes(raw) + b"\x00")
    # Bad magic
    bad_magic = bytearray(raw)
    bad_magic[0] = ord("X")
    with pytest.raises(flc.basic.FalcataError, match="invalid magic"):
        flc.IsolationForest.from_bytes(bytes(bad_magic))
    # Unsupported version
    bad_ver = bytearray(raw)
    bad_ver[8:12] = struct.pack("<I", 99)
    with pytest.raises(flc.basic.FalcataError, match="unsupported format version"):
        flc.IsolationForest.from_bytes(bytes(bad_ver))
    # Unknown flags
    bad_flags = bytearray(raw)
    bad_flags[12:16] = struct.pack("<I", 0x80)
    with pytest.raises(flc.basic.FalcataError, match="unknown format flags"):
        flc.IsolationForest.from_bytes(bytes(bad_flags))
    # Cyclic child link (node 0 -> left_child = 0)
    # Header size = 8 + 4 + 4 + 9*4 + 8 + 16 = 76 bytes; left_child starts at byte 76.
    hdr_bytes = 76
    cyclic = bytearray(raw)
    cyclic[hdr_bytes : hdr_bytes + 4] = struct.pack("<i", 0)
    with pytest.raises(flc.basic.FalcataError, match="cyclic"):
        flc.IsolationForest.from_bytes(bytes(cyclic))
    # Out-of-bounds split feature on root node
    num_trees, stride_nodes = 3, struct.unpack_from("<i", raw, 48)[0]
    total_nodes = num_trees * stride_nodes
    sf_off = hdr_bytes + 2 * total_nodes * 4
    oob_feat = bytearray(raw)
    oob_feat[sf_off : sf_off + 4] = struct.pack("<i", 99)
    with pytest.raises(flc.basic.FalcataError, match="split_feature"):
        flc.IsolationForest.from_bytes(bytes(oob_feat))
    # Non-finite offset
    bad_off = bytearray(raw)
    bad_off[68:76] = struct.pack("<d", float("nan"))
    with pytest.raises(flc.basic.FalcataError, match="non-finite offset"):
        flc.IsolationForest.from_bytes(bytes(bad_off))
    # Mismatched avg_path_length_psi
    bad_c = bytearray(raw)
    bad_c[60:68] = struct.pack("<d", 1e-200)
    with pytest.raises(flc.basic.FalcataError, match="avg_path_length_psi"):
        flc.IsolationForest.from_bytes(bytes(bad_c))
    # Overflowing header (num_trees = INT32_MAX)
    bad_nt = bytearray(raw)
    bad_nt[16:20] = struct.pack("<i", 2**31 - 1)
    with pytest.raises(flc.basic.FalcataError, match="corrupt buffer length|overflow"):
        flc.IsolationForest.from_bytes(bytes(bad_nt))
    # Excessive reachable depth: declare max_depth=1 with a depth-2 chain (0 -> 1,2 and 1 -> 3,4)
    # Build a valid 1-tree max_depth=2 model first, then lower max_depth header field to 1 (stride=3 -> fail stride)
    clf_d2 = flc.IsolationForest(n_estimators=1, max_samples=16, max_depth=2, device_type="cpu", seed=1).fit(X)
    raw_d2 = bytearray(clf_d2.model_to_bytes())
    raw_d2[28:32] = struct.pack("<i", 1)  # max_depth = 1 while stride_nodes = 7 > 3
    with pytest.raises(flc.basic.FalcataError, match="invalid stride_nodes"):
        flc.IsolationForest.from_bytes(bytes(raw_d2))
    # NaN leaf_depth
    ld_off = hdr_bytes + 3 * total_nodes * 4 + total_nodes * 8
    bad_ld = bytearray(raw)
    # Find a leaf node (lc == -1) in tree 0
    leaf_idx = next(i for i in range(total_nodes) if struct.unpack_from("<i", raw, hdr_bytes + i * 4)[0] == -1)
    bad_ld[ld_off + leaf_idx * 8 : ld_off + (leaf_idx + 1) * 8] = struct.pack("<d", float("nan"))
    with pytest.raises(flc.basic.FalcataError, match="invalid leaf_depth"):
        flc.IsolationForest.from_bytes(bytes(bad_ld))

    # Sparse-oblique corruption (OOB proj_col & out-of-range weight)
    clf_obl = flc.IsolationForest(
        n_estimators=2,
        max_samples=16,
        max_depth=3,
        split_axis="sparse_oblique",
        oblique_num_features=2,
        device_type="cpu",
        seed=5,
    ).fit(X)
    raw_obl = bytearray(clf_obl.model_to_bytes())
    obl_stride = struct.unpack_from("<i", raw_obl, 48)[0]
    obl_nodes = 2 * obl_stride
    proj_cols_off = hdr_bytes + obl_nodes * (3 * 4 + 2 * 8 + 1)
    # Find an internal node
    int_idx = next(i for i in range(obl_nodes) if struct.unpack_from("<i", raw_obl, hdr_bytes + i * 4)[0] >= 0)
    bad_pcol = bytearray(raw_obl)
    bad_pcol[proj_cols_off + int_idx * 2 * 4 : proj_cols_off + int_idx * 2 * 4 + 4] = struct.pack("<i", 99)
    with pytest.raises(flc.basic.FalcataError, match="corrupt oblique projection"):
        flc.IsolationForest.from_bytes(bytes(bad_pcol))
    proj_w_off = proj_cols_off + obl_nodes * 2 * 4
    bad_pw = bytearray(raw_obl)
    bad_pw[proj_w_off + int_idx * 2 * 8 : proj_w_off + int_idx * 2 * 8 + 8] = struct.pack("<d", 10.0)
    with pytest.raises(flc.basic.FalcataError, match="corrupt oblique projection"):
        flc.IsolationForest.from_bytes(bytes(bad_pw))


def test_isolation_forest_deepcopy_config_nul_paths_setstate_and_c_api_buffer_contract(tmp_path):
    """Verify deepcopy preserves auto params/negative seed across refit, NUL paths fail, __setstate__ closes old handle, and C buffer contract."""
    rng = np.random.default_rng(17)
    X_small = rng.normal(size=(16, 3)).astype(np.float32)
    X_big = rng.normal(size=(256, 12)).astype(np.float32)

    clf = flc.IsolationForest(
        n_estimators=15,
        max_samples=256,
        max_depth=None,
        split_axis="sparse_oblique",
        oblique_num_features=None,
        contamination=0.05,
        device_type="cpu",
        seed=-42,
    ).fit(X_small)

    cloned = copy.deepcopy(clf)
    assert cloned.max_depth is None
    assert cloned.oblique_num_features is None
    assert cloned.seed == -42
    assert cloned.contamination == 0.05
    np.testing.assert_array_equal(cloned.score_anomaly(X_small), clf.score_anomaly(X_small))

    # Refitting both on larger data must yield identical scores because auto params were preserved!
    clf.fit(X_big)
    cloned.fit(X_big)
    np.testing.assert_array_equal(cloned.score_anomaly(X_big), clf.score_anomaly(X_big))

    # Embedded NUL byte rejection
    with pytest.raises(ValueError, match="NUL"):
        clf.save_model(str(tmp_path / "bad\x00name.flif"))
    with pytest.raises(ValueError, match="NUL"):
        flc.IsolationForest.load_model("/dev/null\x00suffix.flif", device_type="cpu")

    # __setstate__ on an already-fitted instance cleanly replaces the old handle
    old_fin = cloned._finalizer
    assert old_fin is not None
    assert old_fin.alive
    cloned.__setstate__(clf.__getstate__())
    assert not old_fin.alive
    np.testing.assert_array_equal(cloned.score_anomaly(X_big), clf.score_anomaly(X_big))

    # Direct C ABI FLC_IsolationForestSaveToBuffer contract checks
    lib = flc.basic._LIB
    out_len = ctypes.c_int64()
    assert (
        lib.FLC_IsolationForestSaveToBuffer(
            clf._handle, ctypes.c_double(clf.offset_), ctypes.c_int64(0), ctypes.byref(out_len), None
        )
        == 0
    )
    req = int(out_len.value)
    assert req > 76
    # Undersized positive buffer -> returns -1 and populates out_len
    small_buf = ctypes.create_string_buffer(req - 1)
    out_len2 = ctypes.c_int64()
    assert (
        lib.FLC_IsolationForestSaveToBuffer(
            clf._handle, ctypes.c_double(clf.offset_), ctypes.c_int64(req - 1), ctypes.byref(out_len2), small_buf
        )
        == -1
    )
    assert int(out_len2.value) == req
    # Positive buffer_len with NULL buffer -> returns -1
    assert (
        lib.FLC_IsolationForestSaveToBuffer(
            clf._handle, ctypes.c_double(clf.offset_), ctypes.c_int64(req), ctypes.byref(out_len2), None
        )
        == -1
    )
    # Exact-size buffer -> succeeds
    exact_buf = ctypes.create_string_buffer(req)
    assert (
        lib.FLC_IsolationForestSaveToBuffer(
            clf._handle, ctypes.c_double(clf.offset_), ctypes.c_int64(req), ctypes.byref(out_len2), exact_buf
        )
        == 0
    )
    assert exact_buf.raw[:req] == clf.model_to_bytes()
