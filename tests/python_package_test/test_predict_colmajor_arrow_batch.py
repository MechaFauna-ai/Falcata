# coding: utf-8
import numpy as np
import pytest

import falcata as lgb

pa = pytest.importorskip("pyarrow")


def _assert_bit_identical(a: np.ndarray, b: np.ndarray) -> None:
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    np.testing.assert_array_equal(
        np.ascontiguousarray(a).view(np.uint64), np.ascontiguousarray(b).view(np.uint64)
    )


def _train_model(
    objective: str, n_features: int, linear_tree: bool = False
) -> lgb.Booster:
    rng = np.random.default_rng(100 + n_features + (1 if linear_tree else 0))
    n_train = 400
    X = rng.standard_normal((n_train, n_features)).astype(np.float64)
    if linear_tree:
        X[::2, 0] = 0.0
    score = X[:, 0] - 0.5 * X[:, 1] + 0.25 * X[:, 2]
    params = {
        "device_type": "cpu",
        "verbosity": -1,
        "num_threads": 2,
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.1,
        "seed": 7,
        "objective": objective,
    }
    if linear_tree:
        params["linear_tree"] = True
    if objective == "binary":
        y = (score > 0.0).astype(np.int32)
    elif objective == "multiclass":
        params["num_class"] = 4
        y = np.digitize(score, [-0.6, 0.0, 0.6]).astype(np.int32)
    else:
        y = score.astype(np.float32)
    return lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=10)


@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_features", [11, 64, 135])
def test_colmajor_fortran_bit_identical(objective, dtype, n_features):
    bst = _train_model(objective, n_features)
    rng = np.random.default_rng(42 + n_features)
    for nrow in [4, 7, 63, 64, 65, 137]:
        X_c = rng.standard_normal((nrow, n_features)).astype(dtype)
        # Inject NaN, -0.0, +0.0, and tiny values around kZeroThreshold (1e-35f)
        X_c[0, 0] = np.nan
        X_c[1, 1] = dtype(-0.0)
        X_c[2, 2] = dtype(0.0)
        X_c[3, 3] = dtype(1e-36)
        if nrow > 4:
            X_c[4, 4] = dtype(-1e-36)
            X_c[4, 5] = dtype(1e-35)
        X_f = np.asfortranarray(X_c)
        assert X_f.flags["F_CONTIGUOUS"] and not X_f.flags["C_CONTIGUOUS"]

        for raw_score in [False, True]:
            for n_threads in [1, 4]:
                p_c = bst.predict(
                    X_c, device="cpu", raw_score=raw_score, num_threads=n_threads
                )
                p_f = bst.predict(
                    X_f, device="cpu", raw_score=raw_score, num_threads=n_threads
                )
                _assert_bit_identical(p_f, p_c)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_colmajor_fortran_sanitize_and_shape_edge_cases(dtype):
    # linear_tree forces needs_zero_threshold_sanitize == True
    bst = _train_model("regression", 13, linear_tree=True)
    rng = np.random.default_rng(99)
    nrow = 131
    X_full = rng.standard_normal((nrow, 13)).astype(dtype)
    X_full[::5, 0] = dtype(1e-36)
    X_full[1::5, 1] = dtype(-1e-36)
    X_full[2::5, 2] = dtype(-0.0)
    X_full[3::5, 3] = np.nan

    for test_cols in [3, 8, 11, 13, 17]:
        if test_cols <= 13:
            X_c = np.ascontiguousarray(X_full[:, :test_cols])
        else:
            extra = rng.standard_normal((nrow, test_cols - 13)).astype(dtype)
            X_c = np.ascontiguousarray(np.hstack([X_full, extra]))
        X_f = np.asfortranarray(X_c)
        assert X_f.flags["F_CONTIGUOUS"] and not X_f.flags["C_CONTIGUOUS"]

        p_c = bst.predict(
            X_c, device="cpu", predict_disable_shape_check=True, num_threads=4
        )
        p_f = bst.predict(
            X_f, device="cpu", predict_disable_shape_check=True, num_threads=4
        )
        _assert_bit_identical(p_f, p_c)


@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("raw_score", [False, True])
@pytest.mark.parametrize("nrow", [1, 3, 4, 63, 64, 65, 5000])
def test_arrow_table_and_recordbatch_batch_predict_bit_identical(
    objective, raw_score, nrow
):
    n_features = 12
    bst = _train_model(objective, n_features)

    col_types = [
        pa.float64(),
        pa.float32(),
        pa.int8(),
        pa.int16(),
        pa.int32(),
        pa.int64(),
        pa.uint8(),
        pa.uint16(),
        pa.uint32(),
        pa.bool_(),
        pa.float64(),
        pa.float32(),
    ]

    def _build_arrays(n: int, seed: int):
        r = np.random.default_rng(seed)
        arrs = []
        for tp in col_types:
            mask = r.random(n) < 0.08 if n > 0 else np.array([], dtype=bool)
            if tp == pa.bool_():
                vals = r.integers(0, 2, size=n) == 1
            elif pa.types.is_floating(tp):
                vals = r.standard_normal(n)
            else:
                vals = r.integers(0, 40, size=n)
            arrs.append(pa.array(vals, type=tp, mask=mask))
        return arrs

    names = [f"c{j}" for j in range(n_features)]
    if nrow <= 4:
        tbl = pa.table(_build_arrays(nrow, 11), names=names)
    else:
        c1 = nrow // 3
        c2 = nrow - c1
        t0 = pa.table(_build_arrays(0, 10), names=names)
        t1 = pa.table(_build_arrays(c1, 11), names=names)
        t2 = pa.table(_build_arrays(c2, 12), names=names)
        tbl = pa.concat_tables([t0, t1, t2])
    assert len(tbl) == nrow

    X_dense = np.column_stack(
        [
            tbl.column(j).cast(pa.float64()).to_numpy(zero_copy_only=False)
            for j in range(n_features)
        ]
    )

    for n_threads in [1, 4]:
        p_dense = bst.predict(
            X_dense, device="cpu", raw_score=raw_score, num_threads=n_threads
        )
        p_tbl = bst.predict(
            tbl, device="cpu", raw_score=raw_score, num_threads=n_threads
        )
        _assert_bit_identical(p_tbl, p_dense)

    # Also verify single-chunk RecordBatch (exported via Arrow C Data Interface / Table.from_batches)
    batch = pa.RecordBatch.from_arrays(_build_arrays(nrow, 21), names=names)
    X_batch = np.column_stack(
        [
            batch.column(j).cast(pa.float64()).to_numpy(zero_copy_only=False)
            for j in range(n_features)
        ]
    )
    p_batch_dense = bst.predict(
        X_batch, device="cpu", raw_score=raw_score, num_threads=4
    )
    p_batch = bst.predict(
        pa.Table.from_batches([batch]), device="cpu", raw_score=raw_score, num_threads=4
    )
    _assert_bit_identical(p_batch, p_batch_dense)


def test_arrow_padded_stride_64_features_and_short_cols():
    bst = _train_model("regression", 64)
    rng = np.random.default_rng(777)
    nrow = 135
    cols = [
        pa.array(
            rng.standard_normal(nrow).astype(np.float64 if j % 2 == 0 else np.float32),
            mask=(rng.random(nrow) < 0.05),
        )
        for j in range(64)
    ]
    tbl = pa.table(cols, names=[f"f{j}" for j in range(64)])
    X_dense = np.column_stack(
        [
            tbl.column(j).cast(pa.float64()).to_numpy(zero_copy_only=False)
            for j in range(64)
        ]
    )
    _assert_bit_identical(
        bst.predict(tbl, device="cpu", num_threads=4),
        bst.predict(X_dense, device="cpu", num_threads=4),
    )
    # Fewer columns than num_feature with padded row_stride must keep tail columns zeroed
    short_tbl = tbl.select([f"f{j}" for j in range(40)])
    _assert_bit_identical(
        bst.predict(
            short_tbl, device="cpu", predict_disable_shape_check=True, num_threads=4
        ),
        bst.predict(
            X_dense[:, :40],
            device="cpu",
            predict_disable_shape_check=True,
            num_threads=4,
        ),
    )
