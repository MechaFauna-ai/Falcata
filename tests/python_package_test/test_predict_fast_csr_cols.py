# coding: utf-8
"""Parity, caching, and mutation-safety tests for FastConfig CSR, columnar DataFrame, and pred_leaf prediction."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import falcata as flc
from falcata.basic import _InnerPredictor


def _make_dense_model(seed: int, task: str, num_boost_round: int = 16, n: int = 300, p: int = 12):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p), dtype=np.float64)
    # Introduce zeros so CSR representations are genuinely sparse.
    X[rng.random((n, p)) < 0.45] = 0.0
    if task == "regression":
        y = X[:, 0] * 1.4 - X[:, 1] * 0.7 + rng.standard_normal(n) * 0.1
        params = {"objective": "regression", "device_type": "cpu", "num_leaves": 15, "seed": seed, "verbose": -1}
    elif task == "binary":
        y = (X[:, 0] - 0.5 * X[:, 1] + rng.standard_normal(n) * 0.25 > 0).astype(np.float64)
        params = {"objective": "binary", "device_type": "cpu", "num_leaves": 15, "seed": seed, "verbose": -1}
    elif task == "multiclass":
        y = rng.integers(0, 4, size=n)
        params = {
            "objective": "multiclass",
            "num_class": 4,
            "device_type": "cpu",
            "num_leaves": 15,
            "seed": seed,
            "verbose": -1,
        }
    else:
        raise ValueError(task)
    bst = flc.train(params, flc.Dataset(X, label=y), num_boost_round=num_boost_round)
    return bst, X, y, params


def _make_mixed_df(seed: int, n: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c_int_nullable = pd.array(
        [pd.NA if i % 7 == 0 else int(rng.integers(-50, 50)) for i in range(n)],
        dtype="Int64",
    )
    c_bool_nullable = pd.array(
        [pd.NA if i % 11 == 0 else bool(i % 2) for i in range(n)],
        dtype="boolean",
    )
    f64 = rng.standard_normal(n)
    f64[::13] = np.nan
    return pd.DataFrame(
        {
            "f0": f64,
            "f1": rng.standard_normal(n).astype(np.float32),
            "f2": rng.integers(-20, 20, size=n, dtype=np.int32),
            "f3": rng.integers(0, 200, size=n, dtype=np.uint8),
            "f4": pd.Categorical(rng.choice(["a", "b", "c", "d", None], size=n)),
            "f5": c_int_nullable,
            "f6": c_bool_nullable,
            "f7": (rng.random(n) > 0.5),
        }
    )


def _make_mixed_df_model(seed: int, task: str, num_boost_round: int = 16, n: int = 300):
    df = _make_mixed_df(seed, n)
    rng = np.random.default_rng(seed + 1)
    score = np.nan_to_num(df["f0"].to_numpy(), nan=0.0) + df["f1"].to_numpy() * 0.5
    if task == "regression":
        y = score + rng.standard_normal(n) * 0.1
        params = {"objective": "regression", "device_type": "cpu", "num_leaves": 15, "seed": seed, "verbose": -1}
    elif task == "binary":
        y = (score + rng.standard_normal(n) * 0.2 > 0).astype(np.float64)
        params = {"objective": "binary", "device_type": "cpu", "num_leaves": 15, "seed": seed, "verbose": -1}
    elif task == "multiclass":
        y = rng.integers(0, 4, size=n)
        params = {
            "objective": "multiclass",
            "num_class": 4,
            "device_type": "cpu",
            "num_leaves": 15,
            "seed": seed,
            "verbose": -1,
        }
    else:
        raise ValueError(task)
    bst = flc.train(params, flc.Dataset(df, label=y), num_boost_round=num_boost_round)
    return bst, df, y, params


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("data_dtype", [np.float64, np.float32])
@pytest.mark.parametrize("indptr_dtype", [np.int32, np.int64])
def test_csr_fast_bit_exact_parity(task, data_dtype, indptr_dtype):
    bst, X, _, _ = _make_dense_model(11, task, num_boost_round=14)
    inner = _InnerPredictor.from_booster(bst, pred_parameter={})

    for nrow in (0, 1, 3, 4, 17, 128):
        csr = sp.csr_matrix(X[:nrow].astype(data_dtype))
        csr.indptr = csr.indptr.astype(indptr_dtype)
        for mode_kwargs in (
            {},
            {"raw_score": True},
            {"pred_leaf": True},
            {"start_iteration": 2, "num_iteration": 6},
            {"start_iteration": 2, "num_iteration": 6, "pred_leaf": True},
            {"start_iteration": 20, "pred_leaf": True},  # empty leaf range
        ):
            got = bst.predict(csr, device="cpu", **mode_kwargs)
            ref = inner.predict(csr, **mode_kwargs)
            assert got.shape == ref.shape
            assert got.dtype == ref.dtype
            np.testing.assert_array_equal(got, ref)

    # Confirm FastConfig cache was actually populated and reused across batch sizes
    assert len(bst._fast_predict_cache) > 0


def test_csr_fast_edge_cases():
    bst, X, _, _ = _make_dense_model(22, "binary", num_boost_round=12)
    inner = _InnerPredictor.from_booster(bst, pred_parameter={})

    # All-zero sparse matrix (nelem == 0)
    csr_zero = sp.csr_matrix((8, X.shape[1]), dtype=np.float64)
    for kw in ({}, {"raw_score": True}, {"pred_leaf": True}):
        got = bst.predict(csr_zero, device="cpu", **kw)
        ref = inner.predict(csr_zero, **kw)
        assert got.shape == ref.shape
        assert got.dtype == ref.dtype
        np.testing.assert_array_equal(got, ref)

    # Non-canonical CSR (duplicate & unsorted column indices)
    data = np.array([1.5, -0.5, 2.0, 0.25], dtype=np.float64)
    indices = np.array([3, 1, 3, 0], dtype=np.int32)
    indptr = np.array([0, 3, 4], dtype=np.int32)
    csr_noncanon = sp.csr_matrix((data, indices, indptr), shape=(2, X.shape[1]))
    assert not csr_noncanon.has_canonical_format
    np.testing.assert_array_equal(bst.predict(csr_noncanon, device="cpu"), inner.predict(csr_noncanon))

    # int64 indices
    csr_i64 = sp.csr_matrix(X[:10])
    csr_i64.indices = csr_i64.indices.astype(np.int64)
    np.testing.assert_array_equal(bst.predict(csr_i64, device="cpu"), inner.predict(csr_i64))

    # pred_contrib=True on CSR still returns sparse output matching _InnerPredictor
    csr_sub = sp.csr_matrix(X[:10])
    got_contrib = bst.predict(csr_sub, pred_contrib=True, device="cpu")
    ref_contrib = inner.predict(csr_sub, pred_contrib=True)
    assert sp.issparse(got_contrib)
    np.testing.assert_array_equal(got_contrib.toarray(), ref_contrib.toarray())

    # pred_early_stop and num_threads kwargs
    es_kwargs = {"pred_early_stop": True, "pred_early_stop_freq": 2, "pred_early_stop_margin": 0.5, "num_threads": 1}
    inner_es = _InnerPredictor.from_booster(bst, pred_parameter=es_kwargs)
    np.testing.assert_array_equal(bst.predict(csr_sub, device="cpu", **es_kwargs), inner_es.predict(csr_sub))

    # predict_disable_shape_check=True with fewer columns
    csr_narrow = sp.csr_matrix(X[:8, :4])
    inner_narrow = _InnerPredictor.from_booster(bst, pred_parameter={"predict_disable_shape_check": True})
    np.testing.assert_array_equal(
        bst.predict(csr_narrow, device="cpu", predict_disable_shape_check=True),
        inner_narrow.predict(csr_narrow),
    )

    # Single-tree pred_leaf shape MUST be 2-D (nrow, 1) with int32 dtype
    bst_1tree, X1, _, _ = _make_dense_model(23, "regression", num_boost_round=1)
    csr1 = sp.csr_matrix(X1[:5])
    leaf1 = bst_1tree.predict(csr1, pred_leaf=True, device="cpu")
    assert leaf1.shape == (5, 1)
    assert leaf1.dtype == np.int32
    np.testing.assert_array_equal(
        leaf1, _InnerPredictor.from_booster(bst_1tree, pred_parameter={}).predict(csr1, pred_leaf=True)
    )


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_columnar_dataframe_fast_bit_exact_parity(task):
    bst, df_train, _, _ = _make_mixed_df_model(33, task, num_boost_round=14)
    df_test = _make_mixed_df(34, 128)
    inner = _InnerPredictor.from_booster(bst, pred_parameter={})

    for nrow in (1, 3, 4, 17, 128):
        df_sub = df_test.iloc[:nrow]
        for mode_kwargs in (
            {},
            {"raw_score": True},
            {"pred_leaf": True},
            {"pred_contrib": True},
            {"start_iteration": 2, "num_iteration": 6},
            {"start_iteration": 2, "num_iteration": 6, "pred_leaf": True},
            {"start_iteration": 20, "pred_leaf": True},  # empty leaf range
        ):
            got = bst.predict(df_sub, device="cpu", **mode_kwargs)
            ref = inner.predict(df_sub, **mode_kwargs)
            assert got.shape == ref.shape
            assert got.dtype == ref.dtype
            np.testing.assert_array_equal(got, ref)

    # validate_features=True succeeds on matching names and raises on mismatched names
    np.testing.assert_array_equal(
        bst.predict(df_test.iloc[:8], validate_features=True, device="cpu"),
        inner.predict(df_test.iloc[:8], validate_features=True),
    )
    bad_df = df_test.iloc[:8].rename(columns={"f0": "wrong_name"})
    with pytest.raises(flc.basic.FalcataError, match="Expected 'f0' at position 0 but found 'wrong_name'"):
        bst.predict(bad_df, validate_features=True, device="cpu")

    # Reordered / unseen categories in categorical column
    df_reordered = df_test.iloc[:16].copy()
    df_reordered["f4"] = pd.Categorical(
        ["d", "a", "unseen_cat", "b"] * 4,
        categories=["unseen_cat", "d", "c", "b", "a"],
    )
    np.testing.assert_array_equal(bst.predict(df_reordered, device="cpu"), inner.predict(df_reordered))

    # Homogeneous float64 & float32 DataFrames hit cached FastConfig path with exact parity
    bst_f64, X_f64, _, _ = _make_dense_model(35, task, num_boost_round=10)
    inner_f64 = _InnerPredictor.from_booster(bst_f64, pred_parameter={})
    for dt in (np.float64, np.float32):
        df_num = pd.DataFrame(X_f64[:20].astype(dt), columns=[f"Column_{i}" for i in range(X_f64.shape[1])])
        for mode_kwargs in ({}, {"raw_score": True}, {"pred_leaf": True}, {"pred_contrib": True}):
            got = bst_f64.predict(df_num, device="cpu", validate_features=True, **mode_kwargs)
            ref = inner_f64.predict(df_num, validate_features=True, **mode_kwargs)
            assert got.shape == ref.shape
            assert got.dtype == ref.dtype
            np.testing.assert_array_equal(got, ref)
    assert len(bst_f64._fast_predict_cache) > 0


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_dense_pred_leaf_fast_bit_exact_parity(task, dtype):
    bst, X, _, _ = _make_dense_model(44, task, num_boost_round=14)
    inner = _InnerPredictor.from_booster(bst, pred_parameter={})
    X_cast = X.astype(dtype)

    for nrow in (0, 1, 3, 4, 17, 128):
        for mat in (
            np.ascontiguousarray(X_cast[:nrow]),
            np.asfortranarray(X_cast[:nrow]),
            X_cast[: min(len(X_cast), nrow * 2) : 2],
        ):
            for kw in (
                {"pred_leaf": True},
                {"pred_leaf": True, "start_iteration": 3, "num_iteration": 5},
                {"pred_leaf": True, "start_iteration": 20},  # empty range -> (nrow, 0) int32
            ):
                got = bst.predict(mat, device="cpu", **kw)
                ref = inner.predict(mat, **kw)
                assert got.shape == ref.shape
                assert got.dtype == np.int32
                np.testing.assert_array_equal(got, ref)

    # Single-tree pred_leaf must stay 2-D (nrow, 1)
    bst_1tree, X1, _, _ = _make_dense_model(45, "binary", num_boost_round=1)
    leaf1 = bst_1tree.predict(np.ascontiguousarray(X1[:6].astype(dtype)), pred_leaf=True, device="cpu")
    assert leaf1.shape == (6, 1)
    assert leaf1.dtype == np.int32

    # pred_leaf=True + pred_contrib=True precedence matches _InnerPredictor
    got_both = bst.predict(np.ascontiguousarray(X_cast[:5]), pred_leaf=True, pred_contrib=True, device="cpu")
    ref_both = inner.predict(np.ascontiguousarray(X_cast[:5]), pred_leaf=True, pred_contrib=True)
    assert got_both.shape == ref_both.shape
    assert got_both.dtype == ref_both.dtype
    np.testing.assert_array_equal(got_both, ref_both)


def test_cache_reuse_invalidation_and_best_iteration():
    # Train booster step-by-step and verify CSR, columnar DF, and dense pred_leaf invalidate cleanly
    df = _make_mixed_df(55, 200)
    rng = np.random.default_rng(56)
    y = (np.nan_to_num(df["f0"].to_numpy(), nan=0.0) + rng.standard_normal(200) * 0.2 > 0).astype(np.float64)
    bst_df = flc.Booster({"objective": "binary", "num_leaves": 7, "verbose": -1, "seed": 55}, flc.Dataset(df, label=y))
    df8 = df.iloc[:8]

    for it in range(1, 7):
        bst_df.update()
        p_norm = bst_df.predict(df8, device="cpu")
        p_leaf = bst_df.predict(df8, pred_leaf=True, device="cpu")
        inner = _InnerPredictor.from_booster(bst_df, pred_parameter={})
        np.testing.assert_array_equal(p_norm, inner.predict(df8))
        np.testing.assert_array_equal(p_leaf, inner.predict(df8, pred_leaf=True))
        assert p_leaf.shape == (8, it)
        assert len(bst_df._fast_predict_cache) == 2

    # Rollback invalidates cache and shrinks pred_leaf width immediately
    bst_df.rollback_one_iter()
    assert len(bst_df._fast_predict_cache) == 0
    p_leaf_rb = bst_df.predict(df8, pred_leaf=True, device="cpu")
    assert p_leaf_rb.shape == (8, 5)
    np.testing.assert_array_equal(
        p_leaf_rb, _InnerPredictor.from_booster(bst_df, pred_parameter={}).predict(df8, pred_leaf=True)
    )

    # best_iteration respected without stale cache hits for dense, CSR, and DataFrame
    bst_num, X, _, _ = _make_dense_model(57, "binary", num_boost_round=10)
    X8 = np.ascontiguousarray(X[:8])
    csr8 = sp.csr_matrix(X8)
    inner_num = _InnerPredictor.from_booster(bst_num, pred_parameter={})

    assert bst_num.predict(X8, pred_leaf=True, device="cpu").shape == (8, 10)
    assert bst_num.predict(csr8, pred_leaf=True, device="cpu").shape == (8, 10)
    bst_num.best_iteration = 4
    np.testing.assert_array_equal(
        bst_num.predict(X8, pred_leaf=True, device="cpu"), inner_num.predict(X8, num_iteration=4, pred_leaf=True)
    )
    np.testing.assert_array_equal(
        bst_num.predict(csr8, pred_leaf=True, device="cpu"), inner_num.predict(csr8, num_iteration=4, pred_leaf=True)
    )
    np.testing.assert_array_equal(bst_num.predict(csr8, device="cpu"), inner_num.predict(csr8, num_iteration=4))

    # set_leaf_output & reset_parameter invalidate cached CSR/Mat entries
    bst_num.set_leaf_output(0, 0, bst_num.get_leaf_output(0, 0) + 4.0)
    assert len(bst_num._fast_predict_cache) == 0
    np.testing.assert_array_equal(
        bst_num.predict(csr8, raw_score=True, device="cpu"),
        _InnerPredictor.from_booster(bst_num, pred_parameter={}).predict(csr8, num_iteration=4, raw_score=True),
    )

    bst_num.reset_parameter({"sigmoid": 2.5})
    assert len(bst_num._fast_predict_cache) == 0
    np.testing.assert_array_equal(
        bst_num.predict(csr8, device="cpu"),
        _InnerPredictor.from_booster(bst_num, pred_parameter={}).predict(csr8, num_iteration=4),
    )


def test_concurrent_fast_predict_csr_df_and_leaf():
    bst_num, X, _, _ = _make_dense_model(66, "multiclass", num_boost_round=16)
    bst_df, df, _, _ = _make_mixed_df_model(67, "multiclass", num_boost_round=16)
    inner_num = _InnerPredictor.from_booster(bst_num, pred_parameter={})
    inner_df = _InnerPredictor.from_booster(bst_df, pred_parameter={})

    X_sub = np.ascontiguousarray(X[:64])
    ref_dense_leaf = inner_num.predict(X_sub, pred_leaf=True)
    ref_csr_norm = inner_num.predict(sp.csr_matrix(X_sub))
    ref_df_norm = inner_df.predict(df.iloc[:64])
    ref_df_leaf = inner_df.predict(df.iloc[:64], pred_leaf=True)

    def _worker(i: int):
        s = (i * 3) % 48
        e = s + 16
        np.testing.assert_array_equal(
            bst_num.predict(np.ascontiguousarray(X_sub[s:e]), pred_leaf=True, device="cpu"),
            ref_dense_leaf[s:e],
        )
        np.testing.assert_array_equal(
            bst_num.predict(sp.csr_matrix(X_sub[s:e]), device="cpu"),
            ref_csr_norm[s:e],
        )
        np.testing.assert_array_equal(
            bst_df.predict(df.iloc[s:e], device="cpu"),
            ref_df_norm[s:e],
        )
        np.testing.assert_array_equal(
            bst_df.predict(df.iloc[s:e], pred_leaf=True, device="cpu"),
            ref_df_leaf[s:e],
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(32)))


def test_pred_leaf_stale_fast_config_recovers_on_external_update():
    import ctypes  # noqa: PLC0415

    from falcata.basic import _LIB, _safe_call  # noqa: PLC0415

    # Simulate a concurrent/external tree update that happens without clearing Python's _fast_predict_cache.
    df = _make_mixed_df(77, 150)
    rng = np.random.default_rng(78)
    y = (np.nan_to_num(df["f0"].to_numpy(), nan=0.0) + rng.standard_normal(150) * 0.2 > 0).astype(np.float64)
    bst_df = flc.Booster({"objective": "binary", "num_leaves": 7, "verbose": -1, "seed": 77}, flc.Dataset(df, label=y))
    for _ in range(4):
        bst_df.update()
    df6 = df.iloc[:6]
    assert bst_df.predict(df6, pred_leaf=True, device="cpu").shape == (6, 4)
    is_finished = ctypes.c_int(0)
    _safe_call(_LIB.FLC_BoosterUpdateOneIter(bst_df._handle, ctypes.byref(is_finished)))
    got_df = bst_df.predict(df6, pred_leaf=True, device="cpu")
    assert got_df.shape == (6, 5)
    np.testing.assert_array_equal(
        got_df, _InnerPredictor.from_booster(bst_df, pred_parameter={}).predict(df6, pred_leaf=True)
    )

    X = rng.standard_normal((150, 8), dtype=np.float64)
    bst_num = flc.Booster({"objective": "binary", "num_leaves": 7, "verbose": -1, "seed": 79}, flc.Dataset(X, label=y))
    for _ in range(4):
        bst_num.update()
    X6 = np.ascontiguousarray(X[:6])
    csr6 = sp.csr_matrix(X6)
    assert bst_num.predict(X6, pred_leaf=True, device="cpu").shape == (6, 4)
    assert bst_num.predict(csr6, pred_leaf=True, device="cpu").shape == (6, 4)
    _safe_call(_LIB.FLC_BoosterUpdateOneIter(bst_num._handle, ctypes.byref(is_finished)))
    got_dense = bst_num.predict(X6, pred_leaf=True, device="cpu")
    got_csr = bst_num.predict(csr6, pred_leaf=True, device="cpu")
    inner_num = _InnerPredictor.from_booster(bst_num, pred_parameter={})
    assert got_dense.shape == (6, 5)
    assert got_csr.shape == (6, 5)
    np.testing.assert_array_equal(got_dense, inner_num.predict(X6, pred_leaf=True))
    np.testing.assert_array_equal(got_csr, inner_num.predict(csr6, pred_leaf=True))
