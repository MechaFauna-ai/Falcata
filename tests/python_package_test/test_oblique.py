# coding: utf-8
"""ObliquePool: the projection pool must (a) be exactly reproducible and
persistable, and (b) actually help on a rotated decision boundary -- the
workload class it exists for."""

import copy
import json
import pickle

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

import falcata as lgb
from falcata import ObliquePool
from falcata.compat import PANDAS_INSTALLED, pd_DataFrame


def _rotated_problem(n=20_000, p=20, seed=7):
    """y depends only on x0 - x1: the worst case for axis-aligned splits,
    padded with distractor features and some NaNs."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = ((X[:, 0] - X[:, 1]) > 0).astype(np.float64)
    X[rng.random(X.shape) < 0.02] = np.nan
    return X, y


def _auc(X_tr, y_tr, X_te, y_te):
    params = {
        "objective": "binary",
        "device_type": "cpu",
        "num_leaves": 4,
        "max_depth": 3,
        "learning_rate": 0.3,
        "feature_fraction": 0.5,
        "verbosity": -1,
        "seed": 0,
        "deterministic": True,
        "num_threads": 4,
    }
    booster = lgb.train(params, lgb.Dataset(X_tr, label=y_tr), num_boost_round=12)
    return roc_auc_score(y_te, booster.predict(X_te))


def test_pool_beats_axis_aligned_on_rotated_boundary():
    # small train set: the axis-aligned staircase around the diagonal is
    # data-starved, while pool projections landing near x0 - x1 nail it
    X, y = _rotated_problem(n=6_000)
    X_tr, X_te = X[:4_000], X[4_000:]
    y_tr, y_te = y[:4_000], y[4_000:]

    auc_axis = _auc(X_tr, y_tr, X_te, y_te)
    aucs = []
    for seed in range(5):
        pool = ObliquePool(num_projections=64, density=2.0, seed=seed)
        aucs.append(_auc(pool.fit_transform(X_tr), y_tr, pool.transform(X_te), y_te))
    # Every seed improves on axis-aligned, and the best/mean margin is substantial.
    assert min(aucs) > auc_axis, (aucs, auc_axis)
    assert max(aucs) > auc_axis + 0.01, (aucs, auc_axis)


def test_transform_reproducible_and_persistable(tmp_path):
    X, _ = _rotated_problem(n=2_000)
    pool = ObliquePool(num_projections=16, density=3.0, seed=11)
    Z1 = pool.fit_transform(X)

    same = ObliquePool(num_projections=16, density=3.0, seed=11).fit(X)
    np.testing.assert_array_equal(Z1, same.transform(X))

    path = tmp_path / "pool.json"
    pool.save(path)
    loaded = ObliquePool.load(path)
    np.testing.assert_allclose(Z1, loaded.transform(X), rtol=1e-6)

    assert Z1.shape == (X.shape[0], X.shape[1] + 16)
    # augmented matrix must be NaN-free in the projection block
    assert np.isfinite(Z1[:, X.shape[1] :]).all()


def test_shape_mismatch_rejected():
    X, _ = _rotated_problem(n=1_000, p=10)
    pool = ObliquePool(num_projections=4, seed=0).fit(X)
    with pytest.raises(ValueError, match="fitted on 10"):
        pool.transform(X[:, :7])


@pytest.mark.skipif(not PANDAS_INSTALLED, reason="pandas is not installed")
def test_dataframe_transform_preserves_metadata_and_matches_numpy():
    X, _ = _rotated_problem(n=20, p=4)
    columns = ["temperature", "pressure", "humidity", "wind"]
    index = [f"sample-{i}" for i in range(X.shape[0])]
    frame = pd_DataFrame(X, columns=columns, index=index)

    expected = ObliquePool(num_projections=5, density=2.0, seed=7, sample_rows=8).fit_transform(X)
    pool = ObliquePool(num_projections=5, density=2.0, seed=7, sample_rows=8)
    actual = pool.fit_transform(frame)

    assert isinstance(actual, pd_DataFrame)
    assert actual.index.equals(frame.index)
    assert list(actual.columns) == columns + [f"oblique_{i}" for i in range(5)]
    assert pool.feature_names() == list(actual.columns)
    np.testing.assert_allclose(actual.to_numpy(), expected, rtol=1e-6)


@pytest.mark.skipif(not PANDAS_INSTALLED, reason="pandas is not installed")
def test_dataframe_transform_rejects_changed_schema():
    frame = pd_DataFrame(np.arange(24, dtype=np.float32).reshape(8, 3), columns=["a", "b", "c"])
    pool = ObliquePool(num_projections=3, seed=4).fit(frame)

    with pytest.raises(ValueError, match="same order"):
        pool.transform(frame[["b", "a", "c"]])
    with pytest.raises(ValueError, match="fitted on 3"):
        pool.transform(frame[["a", "b"]])
    with pytest.raises(ValueError, match="fitted on 3"):
        pool.transform(frame.assign(d=1.0))
    renamed = frame.copy()
    renamed.columns = ["a", "renamed", "c"]
    with pytest.raises(ValueError, match="same order"):
        pool.transform(renamed)


@pytest.mark.skipif(not PANDAS_INSTALLED, reason="pandas is not installed")
@pytest.mark.parametrize(
    ("columns", "error"),
    [
        (["a", "b", "c", "d", "e", "e", "g"], "unique"),
        (["a", "b", "c", "d", "e", "f", "oblique_0"], "conflict"),
    ],
)
def test_rejected_dataframe_refit_preserves_fitted_state(columns, error):
    original = pd_DataFrame(np.arange(30, dtype=np.float32).reshape(6, 5), columns=list("abcde"))
    pool = ObliquePool(num_projections=3, seed=4).fit(original)
    expected = pool.transform(original)

    invalid = pd_DataFrame(np.arange(42, dtype=np.float32).reshape(6, 7), columns=columns)
    with pytest.raises(ValueError, match=error):
        pool.fit(invalid)

    assert pool.num_features_ == 5
    assert pool.feature_names() == list("abcde") + ["oblique_0", "oblique_1", "oblique_2"]
    np.testing.assert_array_equal(pool.transform(original).to_numpy(), expected.to_numpy())
    with pytest.raises(ValueError, match="fitted on 5"):
        pool.transform(invalid.to_numpy(), check_schema=False)


@pytest.mark.skipif(not PANDAS_INSTALLED, reason="pandas is not installed")
def test_dataframe_and_numpy_crossings_require_explicit_schema_opt_out():
    frame = pd_DataFrame(np.arange(24, dtype=np.float32).reshape(8, 3), columns=["a", "b", "c"])
    dataframe_pool = ObliquePool(num_projections=3, seed=4).fit(frame)

    with pytest.raises(ValueError, match="check_schema=False"):
        dataframe_pool.transform(frame.to_numpy())
    expected = dataframe_pool.transform(frame).to_numpy()
    actual = dataframe_pool.transform(frame.to_numpy(), check_schema=False)
    np.testing.assert_array_equal(actual, expected)

    numpy_pool = ObliquePool(num_projections=3, seed=4).fit(frame.to_numpy())
    numpy_expected = numpy_pool.transform(frame.to_numpy())
    dataframe_actual = numpy_pool.transform(frame)
    assert isinstance(dataframe_actual, pd_DataFrame)
    np.testing.assert_array_equal(dataframe_actual.to_numpy(), numpy_expected)


@pytest.mark.skipif(not PANDAS_INSTALLED, reason="pandas is not installed")
def test_dataframe_column_types_are_part_of_schema_and_output_names_are_strings(tmp_path):
    values = np.arange(24, dtype=np.float32).reshape(8, 3)
    integer_columns = pd_DataFrame(values, columns=[0, 1, 2])
    pool = ObliquePool(num_projections=2, seed=4).fit(integer_columns)
    transformed = pool.transform(integer_columns)

    assert list(transformed.columns) == ["0", "1", "2", "oblique_0", "oblique_1"]
    assert pool.feature_names() == list(transformed.columns)

    string_columns = pd_DataFrame(values, columns=["0", "1", "2"])
    with pytest.raises(ValueError, match="same order"):
        pool.transform(string_columns)

    path = tmp_path / "integer-columns.json"
    pool.save(path)
    loaded = ObliquePool.load(path)
    np.testing.assert_array_equal(loaded.transform(integer_columns).to_numpy(), transformed.to_numpy())
    with pytest.raises(ValueError, match="same order"):
        loaded.transform(string_columns)

    tuple_columns = pd_DataFrame(values, columns=[("group", 0), ("group", 1), ("other", 0)])
    tuple_pool = ObliquePool(num_projections=2, seed=5).fit(tuple_columns)
    tuple_result = tuple_pool.transform(tuple_columns)
    assert list(tuple_result.columns) == [
        "('group', 0)",
        "('group', 1)",
        "('other', 0)",
        "oblique_0",
        "oblique_1",
    ]
    assert tuple_pool.feature_names() == list(tuple_result.columns)


@pytest.mark.skipif(not PANDAS_INSTALLED, reason="pandas is not installed")
def test_nullable_float_dataframe_preserves_float64_originals():
    frame = pd_DataFrame(
        {
            "a": [1.0000000001, None, 3.25, 4.5],
            "b": [5.75, 6.1250000001, None, 8.0],
        }
    ).astype("Float64")
    expected_originals = frame.to_numpy(dtype=np.float64, na_value=np.nan)

    transformed = ObliquePool(num_projections=2, seed=8).fit_transform(frame)

    assert transformed.to_numpy().dtype == np.float64
    np.testing.assert_allclose(
        transformed.iloc[:, :2].to_numpy(),
        expected_originals,
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    )
    assert np.isfinite(transformed.iloc[:, 2:].to_numpy()).all()


@pytest.mark.skipif(not PANDAS_INSTALLED, reason="pandas is not installed")
def test_dataframe_generated_name_collisions_are_always_rejected():
    values = np.arange(24, dtype=np.float32).reshape(8, 3)
    collision = pd_DataFrame(values, columns=["a", "oblique_0", "c"])

    with pytest.raises(ValueError, match="conflict"):
        ObliquePool(num_projections=2).fit(collision)

    numpy_pool = ObliquePool(num_projections=2).fit(values)
    with pytest.raises(ValueError, match="conflict"):
        numpy_pool.transform(collision)


@pytest.mark.skipif(not PANDAS_INSTALLED, reason="pandas is not installed")
def test_dataframe_rejects_duplicate_stringified_names():
    frame = pd_DataFrame(np.arange(24, dtype=np.float32).reshape(8, 3), columns=[0, "0", "other"])
    with pytest.raises(ValueError, match="unique"):
        ObliquePool(num_projections=2).fit(frame)


@pytest.mark.skipif(not PANDAS_INSTALLED, reason="pandas is not installed")
def test_dataframe_schema_is_persisted_backward_compatibly(tmp_path):
    frame = pd_DataFrame(np.arange(24, dtype=np.float32).reshape(8, 3), columns=["a", "b", "c"])
    pool = ObliquePool(num_projections=3, seed=4).fit(frame)
    path = tmp_path / "pool.json"
    pool.save(path)

    blob = json.loads(path.read_text())
    assert blob["format_version"] == 2
    assert len(blob["feature_schema"]) == 3

    loaded = ObliquePool.load(path)
    assert loaded.feature_names() == [
        "a",
        "b",
        "c",
        "oblique_0",
        "oblique_1",
        "oblique_2",
    ]
    with pytest.raises(ValueError, match="same order"):
        loaded.transform(frame[["b", "a", "c"]])

    # Sidecars written by master before DataFrame schemas were added remain
    # loadable as version 1 and do not claim a fitted schema.
    blob["format_version"] = 1
    del blob["feature_names"]
    del blob["feature_schema"]
    path.write_text(json.dumps(blob))
    legacy = ObliquePool.load(path)
    assert legacy.feature_names() == [
        "Column_0",
        "Column_1",
        "Column_2",
        "oblique_0",
        "oblique_1",
        "oblique_2",
    ]
    assert isinstance(legacy.transform(frame), pd_DataFrame)

    # NumPy-fitted pools remain version 1 so old installs can load them.
    numpy_path = tmp_path / "numpy-pool.json"
    ObliquePool(num_projections=3, seed=4).fit(frame.to_numpy()).save(numpy_path)
    assert json.loads(numpy_path.read_text())["format_version"] == 1
    ObliquePool.load(numpy_path)

    blob["format_version"] = 4
    path.write_text(json.dumps(blob))
    with pytest.raises(ValueError, match="unsupported oblique pool format 4"):
        ObliquePool.load(path)


@pytest.mark.skipif(not PANDAS_INSTALLED, reason="pandas is not installed")
def test_version_two_sidecar_requires_complete_schema(tmp_path):
    frame = pd_DataFrame(np.arange(24, dtype=np.float32).reshape(8, 3), columns=["a", "b", "c"])
    path = tmp_path / "pool.json"
    ObliquePool(num_projections=3, seed=4).fit(frame).save(path)
    blob = json.loads(path.read_text())
    del blob["feature_schema"]
    path.write_text(json.dumps(blob))

    with pytest.raises(ValueError, match="invalid feature_schema"):
        ObliquePool.load(path)


@pytest.mark.skipif(not PANDAS_INSTALLED, reason="pandas is not installed")
def test_dataframe_rejects_non_numeric_columns():
    frame = pd_DataFrame({"numeric": [1.0, 2.0], "text": ["one", "two"]})
    with pytest.raises(ValueError, match="numeric"):
        ObliquePool(num_projections=2).fit(frame)


def _reference_numpy_transform(pool, matrix, dtype=None):
    out_dtype = dtype or (matrix.dtype if matrix.dtype in (np.float32, np.float64) else np.float32)
    Z = np.empty((matrix.shape[0], pool.num_projections), dtype=np.float32)
    center = np.asarray(pool.center_, dtype=np.float32)
    scale = np.asarray(pool.scale_, dtype=np.float32)
    for j, (idx, w) in enumerate(zip(pool.feature_idx_, pool.weights_, strict=True)):
        cols = np.asarray(matrix[:, idx], dtype=np.float32)
        cols = np.where(np.isnan(cols), center[idx], cols)
        cols = (cols - center[idx]) / scale[idx]
        Z[:, j] = cols @ np.asarray(w, dtype=np.float32)
    return np.concatenate([np.asarray(matrix, dtype=out_dtype), Z.astype(out_dtype)], axis=1)


@pytest.mark.parametrize(
    "in_dtype",
    [
        np.float16,
        np.float32,
        np.float64,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.bool_,
        np.dtype(">f4"),
    ],
)
@pytest.mark.parametrize("layout", ["C", "F", "strided_cols", "reversed_rows", "reversed_both"])
@pytest.mark.parametrize("out_dtype", [None, np.float32, np.float64])
def test_native_cpu_transform_matches_reference_across_dtypes_and_layouts(in_dtype, layout, out_dtype):
    rng = np.random.default_rng(19)
    fitted = rng.normal(size=(23, 8)).astype(np.float32)
    pool = ObliquePool(num_projections=17, density=3.0, seed=7).fit(fitted)

    if in_dtype == np.bool_:
        host = rng.integers(0, 2, size=(23, 8)).astype(np.bool_)
    elif np.issubdtype(in_dtype, np.unsignedinteger):
        host = rng.integers(0, 50, size=(23, 8)).astype(in_dtype)
    elif np.issubdtype(in_dtype, np.signedinteger):
        host = rng.integers(-25, 25, size=(23, 8)).astype(in_dtype)
    else:
        host = (fitted * 3.0).astype(in_dtype)
        host[0, 2] = np.nan
        host[1, pool.feature_idx_[0][0]] = np.inf
        host[2, 1] = -np.inf
        pool.weights_[0][0] = 0.0

    if layout == "F":
        mat = np.asfortranarray(host)
    elif layout == "strided_cols":
        mat = np.repeat(host, 2, axis=1)[:, ::2]
    elif layout == "reversed_rows":
        mat = host[::-1].copy()[::-1]
    elif layout == "reversed_both":
        mat = host[::-1, ::-1].copy()[::-1, ::-1]
    else:
        mat = host

    with np.errstate(invalid="ignore"):
        expected = _reference_numpy_transform(pool, mat, dtype=out_dtype)
        actual = pool.transform(mat, dtype=out_dtype)

    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    np.testing.assert_allclose(
        actual[:, : mat.shape[1]], expected[:, : mat.shape[1]], rtol=0.0, atol=0.0, equal_nan=True
    )
    np.testing.assert_allclose(
        actual[:, mat.shape[1] :], expected[:, mat.shape[1] :], rtol=2e-6, atol=2e-6, equal_nan=True
    )


def test_native_cpu_transform_empty_batch_and_direct_path():
    rng = np.random.default_rng(5)
    # p=64, K=4 -> total_terms < p exercises the direct (non-norm-block) C++ path
    X = rng.normal(size=(500, 64)).astype(np.float32)
    X[rng.random(X.shape) < 0.05] = np.nan
    pool = ObliquePool(num_projections=4, density=2.0, seed=9).fit(X)

    expected = _reference_numpy_transform(pool, X)
    actual = pool.transform(X)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6, equal_nan=True)

    # Empty batch (0 rows)
    empty_res = pool.transform(np.empty((0, 64), dtype=np.float64))
    assert empty_res.shape == (0, 68)
    assert empty_res.dtype == np.float64


def test_native_cpu_transform_tracks_mutations_and_pickle_roundtrip():
    rng = np.random.default_rng(31)
    X = rng.normal(size=(32, 6)).astype(np.float32)
    pool = ObliquePool(num_projections=8, density=3.0, seed=13).fit(X)
    before = pool.transform(X)

    # In-place mutation of weights and center must not return stale cached values
    pool.weights_[0][0] += 1.5
    pool.center_[0] -= 0.75
    after = pool.transform(X)
    expected_after = _reference_numpy_transform(pool, X)
    np.testing.assert_allclose(after, expected_after, rtol=2e-6, atol=2e-6)
    assert not np.allclose(before, after)

    # Pickle roundtrip rebuilds packed metadata cleanly
    restored = pickle.loads(pickle.dumps(pool))
    np.testing.assert_array_equal(restored.transform(X), after)

    # Invalid metadata mutations must raise ValueError
    pool_bad_w = pickle.loads(pickle.dumps(pool))
    pool_bad_w.weights_[0] = pool_bad_w.weights_[0][:-1]
    with pytest.raises(ValueError, match="metadata"):
        pool_bad_w.transform(X)

    pool_bad_idx = pickle.loads(pickle.dumps(pool))
    pool_bad_idx.feature_idx_[0][0] = 6
    with pytest.raises(ValueError, match="metadata"):
        pool_bad_idx.transform(X)

    pool_bad_center = pickle.loads(pickle.dumps(pool))
    pool_bad_center.center_ = pool_bad_center.center_[:-1]
    with pytest.raises(ValueError, match="metadata"):
        pool_bad_center.transform(X)


def test_legacy_pickle_without_packed_cache_and_deepcopy():
    rng = np.random.default_rng(47)
    X = rng.normal(size=(24, 6)).astype(np.float32)
    pool = ObliquePool(num_projections=8, density=3.0, seed=5).fit(X)
    expected = pool.transform(X)

    # Pickle state must omit internal _packed_* cache entries
    state = pool.__getstate__()
    assert not any(k.startswith("_packed_") for k in state)

    # Simulate a pre-PR / 1.3.0 unpickled pool whose __dict__ lacks _packed_*
    legacy_pool = ObliquePool.__new__(ObliquePool)
    legacy_pool.__setstate__(copy.deepcopy(state))
    np.testing.assert_array_equal(legacy_pool.transform(X), expected)

    # Even if __setstate__ was bypassed entirely, _get_cpu_packed_metadata stays safe
    raw_legacy = ObliquePool.__new__(ObliquePool)
    raw_legacy.__dict__.update(copy.deepcopy(state))
    np.testing.assert_array_equal(raw_legacy.transform(X), expected)

    # copy.deepcopy produces an independent pool whose mutations don't leak back
    cloned = copy.deepcopy(pool)
    np.testing.assert_array_equal(cloned.transform(X), expected)
    cloned.weights_[0][0] += 2.0
    np.testing.assert_array_equal(pool.transform(X), expected)
    assert not np.allclose(cloned.transform(X), expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_unaligned_c_contiguous_input_buffer(dtype):
    rng = np.random.default_rng(53)
    src = rng.normal(size=(25, 6)).astype(dtype)
    src[2, 3] = np.nan
    pool = ObliquePool(num_projections=10, density=3.0, seed=11).fit(src)
    expected = _reference_numpy_transform(pool, src)

    raw = bytearray(1 + src.nbytes)
    raw[1:] = src.tobytes(order="C")
    unaligned = np.frombuffer(raw, dtype=dtype, offset=1).reshape(src.shape)
    assert unaligned.flags["C_CONTIGUOUS"]
    assert not unaligned.flags["ALIGNED"]

    actual = pool.transform(unaligned)
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(
        actual[:, : src.shape[1]], expected[:, : src.shape[1]], rtol=0.0, atol=0.0, equal_nan=True
    )
    np.testing.assert_allclose(
        actual[:, src.shape[1] :], expected[:, src.shape[1] :], rtol=2e-6, atol=2e-6, equal_nan=True
    )


def test_embedded_oblique_booster_cpu_all_paths_and_serialization(tmp_path):
    """Embedded ObliquePool inside C++ Booster matches external transform bit-for-bit across all CPU paths & formats."""
    rng = np.random.default_rng(101)
    n_tr, n_te, p_raw, k_proj = 320, 64, 8, 12
    X_tr = rng.normal(size=(n_tr, p_raw)).astype(np.float32)
    X_te = rng.normal(size=(n_te, p_raw)).astype(np.float32)
    X_tr[3, 1] = np.nan
    X_te[0, 2] = np.nan
    X_te[5, 4] = 1e-40  # sub-kZeroThreshold raw value: must NOT be zeroed before projection!
    y_tr = (X_tr[:, 0] * 1.5 - X_tr[:, 1] + 0.7 * X_tr[:, 2] > 0.0).astype(np.float32)

    pool = ObliquePool(num_projections=k_proj, density=3.0, seed=19).fit(X_tr)
    X_tr_aug = pool.transform(X_tr)
    X_te_aug_f32 = pool.transform(X_te)
    X_te_f64 = X_te.astype(np.float64)
    X_te_aug_f64 = pool.transform(X_te_f64)

    params = {"objective": "binary", "device_type": "cpu", "num_leaves": 15, "learning_rate": 0.1, "verbose": -1}
    ref_bst = lgb.train(params, lgb.Dataset(X_tr_aug, label=y_tr), num_boost_round=15)
    assert not ref_bst.has_oblique_pool
    assert ref_bst.oblique_pool_info() is None

    expected_f32 = ref_bst.predict(X_te_aug_f32, device="cpu")
    expected_f64 = ref_bst.predict(X_te_aug_f64, device="cpu")
    expected_raw = ref_bst.predict(X_te_aug_f32, raw_score=True, device="cpu")
    expected_leaf = ref_bst.predict(X_te_aug_f32, pred_leaf=True, device="cpu")
    expected_contrib = ref_bst.predict(X_te_aug_f32, pred_contrib=True, device="cpu")

    # Attach ObliquePool natively into a clone of the Booster
    emb_bst = lgb.Booster(model_str=ref_bst.model_to_string())
    emb_bst.set_oblique_pool(pool)
    assert emb_bst.has_oblique_pool
    assert emb_bst.oblique_pool_info() == (p_raw, k_proj)

    # Batch C-contiguous float32 & float64, F-contiguous float32 & float64, single-row (1, p_raw), small batch (2, p_raw)
    np.testing.assert_array_equal(emb_bst.predict(X_te, device="cpu"), expected_f32)
    np.testing.assert_array_equal(emb_bst.predict(X_te_f64, device="cpu"), expected_f64)
    np.testing.assert_array_equal(emb_bst.predict(np.asfortranarray(X_te), device="cpu"), expected_f32)
    np.testing.assert_array_equal(emb_bst.predict(np.asfortranarray(X_te_f64), device="cpu"), expected_f64)
    np.testing.assert_array_equal(emb_bst.predict(X_te[:1], device="cpu"), expected_f32[:1])
    np.testing.assert_array_equal(emb_bst.predict(X_te_f64[:1], device="cpu"), expected_f64[:1])
    np.testing.assert_array_equal(emb_bst.predict(X_te[:2], device="cpu"), expected_f32[:2])
    np.testing.assert_array_equal(emb_bst.predict(X_te, raw_score=True, device="cpu"), expected_raw)
    np.testing.assert_array_equal(emb_bst.predict(X_te, pred_leaf=True, device="cpu"), expected_leaf)
    np.testing.assert_allclose(
        emb_bst.predict(X_te, pred_contrib=True, device="cpu"), expected_contrib, rtol=1e-12, atol=1e-12
    )

    # CSR sparse input
    scipy_sparse = pytest.importorskip("scipy.sparse")
    X_te_no_nan = np.nan_to_num(X_te_f64, nan=0.0)
    expected_csr = ref_bst.predict(pool.transform(X_te_no_nan), device="cpu")
    np.testing.assert_allclose(
        emb_bst.predict(scipy_sparse.csr_matrix(X_te_no_nan), device="cpu"), expected_csr, rtol=1e-12, atol=1e-12
    )

    # Text model save/load round-trip (zero sidecar)
    txt_path = tmp_path / "embedded_oblique.txt"
    emb_bst.save_model(txt_path)
    reloaded_txt = lgb.Booster(model_file=txt_path)
    assert reloaded_txt.has_oblique_pool
    assert reloaded_txt.oblique_pool_info() == (p_raw, k_proj)
    np.testing.assert_array_equal(reloaded_txt.predict(X_te, device="cpu"), expected_f32)

    # Binary .falb save/load round-trip (zero sidecar)
    falb_path = tmp_path / "embedded_oblique.falb"
    emb_bst.save_model(falb_path)
    reloaded_falb = lgb.Booster(model_file=falb_path)
    assert reloaded_falb.has_oblique_pool
    assert reloaded_falb.oblique_pool_info() == (p_raw, k_proj)
    np.testing.assert_array_equal(reloaded_falb.predict(X_te, device="cpu"), expected_f32)

    # Pickle round-trip
    unpickled = pickle.loads(pickle.dumps(emb_bst))
    assert unpickled.has_oblique_pool
    np.testing.assert_array_equal(unpickled.predict(X_te, device="cpu"), expected_f32)

    # Wrong width rejected even with predict_disable_shape_check=True when < num_raw_features
    with pytest.raises(lgb.basic.FalcataError, match="expected raw input features"):
        emb_bst.predict(X_te[:, :-1], device="cpu")
    with pytest.raises(lgb.basic.FalcataError, match="fewer than the model's embedded oblique pool"):
        emb_bst.predict(X_te[:, :-1], device="cpu", predict_disable_shape_check=True)
    with pytest.raises(lgb.basic.FalcataError, match="expected raw input features"):
        emb_bst.predict(X_te_aug_f32, device="cpu")

    # clear_oblique_pool restores augmented-width input behavior
    emb_bst.clear_oblique_pool()
    assert not emb_bst.has_oblique_pool
    np.testing.assert_array_equal(emb_bst.predict(X_te_aug_f32, device="cpu"), expected_f32)


def test_embedded_oblique_booster_mixed_dataframe_with_categoricals(tmp_path):
    """Mixed numeric+categorical pandas DataFrame predicts straight through C++ columnar path without pd.concat."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(107)
    n = 360
    df = pd.DataFrame(
        {
            "num_a": rng.normal(size=n).astype(np.float32),
            "cat_0": pd.Categorical(rng.choice(["red", "green", "blue"], size=n)),
            "num_b": rng.normal(size=n).astype(np.float32),
            "cat_1": pd.Categorical(rng.choice(["x", "y", "z", "w"], size=n)),
            "num_c": rng.normal(size=n).astype(np.float32),
        }
    )
    df.loc[4, "num_a"] = np.nan
    df.loc[310, "num_b"] = np.nan
    y = (df["num_a"].fillna(0.0) - 0.8 * df["num_b"].fillna(0.0) + (df["cat_0"] == "red").astype(float) > 0.2).astype(
        np.float32
    )

    num_cols = ["num_a", "num_b", "num_c"]
    raw_col_indices = [0, 2, 4]
    df_tr, df_te = df.iloc[:300].reset_index(drop=True), df.iloc[300:].reset_index(drop=True)
    pool = ObliquePool(num_projections=10, density=2.5, seed=7).fit(df_tr[num_cols].to_numpy(dtype=np.float32))

    def augment_df(frame):
        z = pool.transform(frame[num_cols].to_numpy(dtype=np.float32))[:, len(num_cols) :]
        z_df = pd.DataFrame(z, index=frame.index, columns=[f"__oblique_{j}" for j in range(z.shape[1])])
        return pd.concat([frame, z_df], axis=1)

    df_tr_aug = augment_df(df_tr)
    df_te_aug = augment_df(df_te)
    ref_bst = lgb.train(
        {"objective": "binary", "device_type": "cpu", "num_leaves": 15, "verbose": -1},
        lgb.Dataset(df_tr_aug, label=y[:300]),
        num_boost_round=15,
    )
    expected = ref_bst.predict(df_te_aug, device="cpu")

    emb_bst = lgb.Booster(model_str=ref_bst.model_to_string())
    emb_bst.set_oblique_pool(pool, num_raw_features=df.shape[1], raw_col_indices=raw_col_indices)
    assert emb_bst.oblique_pool_info() == (df.shape[1], 10)

    # Direct raw DataFrame prediction (hits FLC_BoosterPredictForColumnArraysFast with zero pd.concat!)
    actual = emb_bst.predict(df_te, device="cpu")
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    actual_val = emb_bst.predict(df_te, device="cpu", validate_features=True)
    np.testing.assert_allclose(actual_val, expected, rtol=1e-12, atol=1e-12)

    # Wrong DataFrame column name rejected by validate_features=True
    df_bad = df_te.rename(columns={"num_b": "wrong_name"})
    with pytest.raises(lgb.basic.FalcataError, match="Expected 'num_b' at position 2"):
        emb_bst.predict(df_bad, device="cpu", validate_features=True)

    # Reload from .falb and predict raw DataFrame directly
    falb_path = tmp_path / "mixed_cat_oblique.falb"
    emb_bst.save_model(falb_path)
    reloaded = lgb.Booster(model_file=falb_path)
    np.testing.assert_allclose(reloaded.predict(df_te, device="cpu"), expected, rtol=1e-12, atol=1e-12)


def test_embedded_oblique_booster_cuda_host_and_device_parity():
    """CUDA fused predict (host float32/float64 + on-device PyTorch CUDA tensor) matches CPU bit-for-bit."""
    if not lgb.basic._cuda_predictor_usable():
        pytest.skip("CUDA predictor not available")
    rng = np.random.default_rng(131)
    n_tr, n_te, p_raw, k_proj = 400, 128, 10, 16
    X_tr = rng.normal(size=(n_tr, p_raw)).astype(np.float32)
    X_te = rng.normal(size=(n_te, p_raw)).astype(np.float32)
    X_te[1, 3] = np.nan
    y_tr = (X_tr[:, 0] + 0.5 * X_tr[:, 2] - X_tr[:, 4] > 0.0).astype(np.float32)

    pool = ObliquePool(num_projections=k_proj, density=3.0, seed=23).fit(X_tr)
    X_tr_aug = pool.transform(X_tr)
    ref_bst = lgb.train(
        {"objective": "binary", "device_type": "cuda", "num_leaves": 15, "verbose": -1},
        lgb.Dataset(X_tr_aug, label=y_tr),
        num_boost_round=20,
    )
    emb_bst = lgb.Booster(model_str=ref_bst.model_to_string())
    emb_bst.set_oblique_pool(pool)

    cpu_f32 = emb_bst.predict(X_te, device="cpu")
    cpu_f64 = emb_bst.predict(X_te.astype(np.float64), device="cpu")
    cpu_leaf = emb_bst.predict(X_te, pred_leaf=True, device="cpu")
    cpu_contrib = emb_bst.predict(X_te, pred_contrib=True, device="cpu")

    # Host float32 (C-order & F-order), host float64, deterministic bit-identity, leaf, contrib
    np.testing.assert_array_equal(emb_bst.predict(X_te, device="cuda", deterministic=True), cpu_f32)
    np.testing.assert_array_equal(emb_bst.predict(np.asfortranarray(X_te), device="cuda", deterministic=True), cpu_f32)
    np.testing.assert_array_equal(emb_bst.predict(X_te.astype(np.float64), device="cuda", deterministic=True), cpu_f64)
    np.testing.assert_allclose(
        emb_bst.predict(X_te, device="cuda", deterministic=False), cpu_f32, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_array_equal(emb_bst.predict(X_te, pred_leaf=True, device="cuda"), cpu_leaf)
    np.testing.assert_allclose(
        emb_bst.predict(X_te, pred_contrib=True, device="cuda"), cpu_contrib, rtol=1e-12, atol=1e-12
    )

    # On-device CUDA tensor (zero H2D input transfer!)
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            t_f32 = torch.from_numpy(X_te).cuda()
            out_dev = emb_bst.predict(t_f32, device="cuda", deterministic=True)
            out_np = out_dev.cpu().numpy() if hasattr(out_dev, "cpu") else np.asarray(out_dev)
            np.testing.assert_array_equal(out_np, cpu_f32)
            out_contrib_dev = emb_bst.predict(t_f32, pred_contrib=True, device="cuda")
            out_contrib_np = (
                out_contrib_dev.cpu().numpy() if hasattr(out_contrib_dev, "cpu") else np.asarray(out_contrib_dev)
            )
            np.testing.assert_allclose(out_contrib_np, cpu_contrib, rtol=1e-12, atol=1e-12)
    except ImportError:
        pass

    # Multi-chunk CUDA (both host lanes and on-device chunks, including pred_contrib)
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    script = "\n".join(
        [
            "import numpy as np, falcata as lgb",
            "from falcata.oblique import ObliquePool",
            "rng = np.random.default_rng(131)",
            "X_tr = rng.normal(size=(300, 10)).astype(np.float32)",
            "X_te = rng.normal(size=(130, 10)).astype(np.float32)",
            "y = (X_tr[:, 0] - X_tr[:, 1] > 0).astype(np.float32)",
            "pool = ObliquePool(num_projections=12, density=3.0, seed=5).fit(X_tr)",
            "bst = lgb.train({'objective': 'binary', 'device_type': 'cuda', 'num_leaves': 15, 'verbose': -1}, lgb.Dataset(pool.transform(X_tr), label=y), num_boost_round=10)",
            "emb = lgb.Booster(model_str=bst.model_to_string()).set_oblique_pool(pool)",
            "cpu_p = emb.predict(X_te, device='cpu')",
            "cpu_c = emb.predict(X_te, pred_contrib=True, device='cpu')",
            "np.testing.assert_array_equal(emb.predict(X_te, device='cuda', deterministic=True), cpu_p)",
            "assert emb.cuda_predict_stats['num_chunks'] >= 4",
            "np.testing.assert_allclose(emb.predict(X_te, pred_contrib=True, device='cuda'), cpu_c, rtol=1e-12, atol=1e-12)",
            "assert emb.cuda_predict_stats['num_chunks'] >= 4",
            "try:",
            "    import torch",
            "    if torch.cuda.is_available():",
            "        t = torch.from_numpy(X_te).cuda()",
            "        np.testing.assert_array_equal(emb.predict(t, device='cuda', deterministic=True).cpu().numpy(), cpu_p)",
            "        assert emb.cuda_predict_stats['num_chunks'] >= 4",
            "        np.testing.assert_allclose(emb.predict(t, pred_contrib=True, device='cuda').cpu().numpy(), cpu_c, rtol=1e-12, atol=1e-12)",
            "        assert emb.cuda_predict_stats['num_chunks'] >= 4",
            "except ImportError:",
            "    pass",
        ]
    )
    env = dict(os.environ, FALCATA_DEBUG="predict_chunk_rows=32")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Multi-chunk CUDA failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_embedded_oblique_booster_edge_cases_and_formats(tmp_path):
    """Covers CSC, float16/int16, wide >1024 raw features, file predict, zero_terms, init_model/refit, and sklearn."""
    from scipy import sparse  # noqa: PLC0415

    rng = np.random.default_rng(203)
    n_tr, n_te, p_raw, k_proj = 240, 48, 8, 10
    X_tr = rng.normal(size=(n_tr, p_raw)).astype(np.float32)
    X_te = rng.normal(size=(n_te, p_raw)).astype(np.float32)
    y_tr = (X_tr[:, 0] - 0.6 * X_tr[:, 2] + 0.3 * X_tr[:, 5] > 0.0).astype(np.float32)

    pool = ObliquePool(num_projections=k_proj, density=3.0, seed=19).fit(X_tr)
    X_tr_aug = pool.transform(X_tr)
    ref_bst = lgb.train(
        {"objective": "binary", "device_type": "cpu", "num_leaves": 15, "verbose": -1},
        lgb.Dataset(X_tr_aug, label=y_tr),
        num_boost_round=12,
    )
    emb_bst = lgb.Booster(model_str=ref_bst.model_to_string()).set_oblique_pool(pool)
    expected_f32 = ref_bst.predict(pool.transform(X_te), device="cpu")

    # CSC sparse input
    np.testing.assert_allclose(
        emb_bst.predict(sparse.csc_matrix(X_te), device="cpu"), expected_f32, rtol=1e-12, atol=1e-12
    )

    # float16 and int16 inputs on CPU
    X_te_f16 = X_te.astype(np.float16)
    expected_f16 = ref_bst.predict(pool.transform(X_te_f16.astype(np.float32)), device="cpu")
    np.testing.assert_allclose(emb_bst.predict(X_te_f16, device="cpu"), expected_f16, rtol=1e-12, atol=1e-12)
    X_te_i16 = np.round(X_te * 10.0).astype(np.int16)
    expected_i16 = ref_bst.predict(pool.transform(X_te_i16.astype(np.float32)), device="cpu")
    np.testing.assert_allclose(emb_bst.predict(X_te_i16, device="cpu"), expected_i16, rtol=1e-12, atol=1e-12)

    # Duplicate raw_col_indices rejected; zero_terms rejected when trees split on oblique columns
    with pytest.raises(ValueError, match="duplicate column indices"):
        emb_bst.set_oblique_pool(pool, num_raw_features=p_raw, raw_col_indices=[0, 0, 2, 3, 4, 5, 6, 7])
    with pytest.raises(ValueError, match="zero_terms=True cannot be used"):
        emb_bst.set_oblique_pool(pool, zero_terms=True)

    # init_model and refit raise clear actionable errors
    with pytest.raises(lgb.basic.FalcataError, match="init_model is not supported directly"):
        lgb.train(
            {"objective": "binary", "device_type": "cpu", "verbose": -1},
            lgb.Dataset(X_tr_aug, label=y_tr),
            num_boost_round=2,
            init_model=emb_bst,
        )
    with pytest.raises(lgb.basic.FalcataError, match="refit\\(\\) is not supported directly"):
        emb_bst.refit(X_te, (y_tr[:n_te] > 0.5).astype(np.float32))

    # zero_terms=True succeeds when trees only split on raw features (CPU and CUDA)
    ref_raw_only = lgb.train(
        {
            "objective": "binary",
            "device_type": "cpu",
            "num_leaves": 7,
            "interaction_constraints": [[0, 1, 2, 3, 4, 5, 6, 7]],
            "feature_contri": [1.0] * p_raw + [0.0] * k_proj,
            "verbose": -1,
        },
        lgb.Dataset(X_tr_aug, label=y_tr),
        num_boost_round=5,
    )
    if int(np.sum(ref_raw_only.feature_importance(importance_type="split")[p_raw:])) == 0:
        zt_bst = lgb.Booster(model_str=ref_raw_only.model_to_string()).set_oblique_pool(pool, zero_terms=True)
        zt_expected = ref_raw_only.predict(pool.transform(X_te), device="cpu")
        np.testing.assert_array_equal(zt_bst.predict(X_te, device="cpu"), zt_expected)
        if lgb.basic._cuda_predictor_usable():
            np.testing.assert_array_equal(zt_bst.predict(X_te, device="cuda", deterministic=True), zt_expected)

    # File predict (no header, with header, and missing raw feature in header rejected)
    no_hdr_file = tmp_path / "raw_no_hdr.csv"
    np.savetxt(no_hdr_file, X_te, delimiter=",", fmt="%.8g")
    np.testing.assert_allclose(
        emb_bst.predict(str(no_hdr_file), data_has_header=False), expected_f32, rtol=1e-6, atol=1e-6
    )
    hdr_file = tmp_path / "raw_hdr.csv"
    hdr_cols = [f"Column_{i}" for i in range(p_raw)]
    np.savetxt(hdr_file, X_te, delimiter=",", header=",".join(hdr_cols), comments="", fmt="%.8g")
    np.testing.assert_allclose(emb_bst.predict(str(hdr_file), data_has_header=True), expected_f32, rtol=1e-6, atol=1e-6)
    bad_hdr_file = tmp_path / "raw_bad_hdr.csv"
    np.savetxt(bad_hdr_file, X_te[:, :-1], delimiter=",", header=",".join(hdr_cols[:-1]), comments="", fmt="%.8g")
    with pytest.raises(lgb.basic.FalcataError, match="missing from data file header"):
        emb_bst.predict(str(bad_hdr_file), data_has_header=True)

    # Wide raw feature count (> kMaxStackNormCols = 1024 -> exercises non-stack path)
    p_wide = 1100
    X_w_tr = rng.normal(size=(80, p_wide)).astype(np.float32)
    X_w_te = rng.normal(size=(16, p_wide)).astype(np.float32)
    y_w = (X_w_tr[:, 0] + X_w_tr[:, 1050] > 0.0).astype(np.float32)
    pool_w = ObliquePool(num_projections=8, density=4.0, seed=31).fit(X_w_tr)
    ref_w = lgb.train(
        {"objective": "binary", "device_type": "cpu", "num_leaves": 7, "verbose": -1},
        lgb.Dataset(pool_w.transform(X_w_tr), label=y_w),
        num_boost_round=6,
    )
    emb_w = lgb.Booster(model_str=ref_w.model_to_string()).set_oblique_pool(pool_w)
    np.testing.assert_array_equal(
        emb_w.predict(X_w_te, device="cpu"), ref_w.predict(pool_w.transform(X_w_te), device="cpu")
    )

    # sklearn wrapper respects raw feature count once oblique pool is embedded
    clf = lgb.LGBMClassifier(n_estimators=8, num_leaves=7, verbose=-1)
    clf.fit(X_tr_aug, (y_tr > 0.5).astype(int))
    clf_expected = clf.predict_proba(pool.transform(X_te))
    clf.booster_.set_oblique_pool(pool)
    assert clf.n_features_ == p_raw
    assert clf.n_features_in_ == p_raw
    np.testing.assert_array_equal(clf.predict_proba(X_te), clf_expected)
