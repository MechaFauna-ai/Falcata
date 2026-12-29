# coding: utf-8
"""``CatCTRPool.transform`` and ``FeaturePool.transform`` give the same values with ``device="cuda"`` as on the CPU."""

import ctypes
from os import getenv

import numpy as np
import pytest

from falcata import CatCTRPool, FeaturePool
from falcata.basic import FalcataError, _safe_call
from falcata.libpath import _LIB

pytestmark = pytest.mark.skipif(getenv("TASK", "") != "cuda", reason="needs a CUDA build and device")


def make_data(rng, nrow):
    X = np.column_stack(
        [
            rng.normal(size=(nrow, 6)) * 3.5,
            rng.random((nrow, 3)) > 0.7,
            rng.integers(0, 12, nrow),
            rng.integers(0, 40, nrow),
            rng.integers(0, 250, nrow),
        ]
    ).astype(np.float64)
    X[rng.random(X.shape) < 0.03] = np.nan
    filled = np.nan_to_num(X)
    y = filled[:, 0] * filled[:, 1] + (filled[:, 9] % 4 == 0) + 0.2 * rng.normal(size=nrow)
    return X, y


def fit_ctr(X, y):
    pool = CatCTRPool(max_order=2, max_pairs=3, priors=(1.0, 10.0), max_rsfc_specs=4, rsfc_min_gain=0.0, seed=7)
    pool.fit_transform(X, (y > 0).astype(np.float64), categorical_cols=[9, 10, 11], numeric_cols=list(range(9)))
    assert pool.num_rsfc_specs_ > 0
    return pool


def fit_features(X, y):
    pool = FeaturePool(max_freq_cols=3, enable_row_stats=True, svd_rank=4, min_interaction_gain=0.0)
    pool.fit_transform(X, y, numeric_cols=list(range(9)), categorical_cols=[9, 10, 11])
    assert pool.num_generated_features_ > 0
    return pool


@pytest.fixture(scope="module", params=[fit_ctr, fit_features], ids=["ctr", "features"])
def pool(request):
    return request.param(*make_data(np.random.default_rng(1), 3000))


def check(pool, X, **kwargs):
    expected = pool.transform(X, device="cpu", **kwargs)
    actual = pool.transform(X, device="cuda", **kwargs)
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    return actual


@pytest.mark.parametrize("copy_orig", [True, False])
@pytest.mark.parametrize("out_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("in_dtype", [np.float32, np.float64])
def test_same_values_as_cpu(pool, in_dtype, out_dtype, copy_orig):
    X = make_data(np.random.default_rng(2), 1500)[0].astype(in_dtype)
    out = check(pool, X, dtype=out_dtype, copy_orig=copy_orig)
    if copy_orig:
        np.testing.assert_array_equal(out[:, : X.shape[1]], X.astype(out_dtype))


@pytest.mark.parametrize("nrow", [0, 1, 511, 512])
def test_few_rows(pool, nrow):
    assert len(check(pool, make_data(np.random.default_rng(3), nrow)[0])) == nrow


def test_several_chunks(pool):
    X = make_data(np.random.default_rng(4), 400_003)[0]
    np.testing.assert_array_equal(check(pool, X)[:, : X.shape[1]], X.astype(np.float32))


def test_unusual_values(pool):
    X = make_data(np.random.default_rng(5), 9)[0]
    special = [np.nan, np.inf, -np.inf, -0.0, -1.0, 0.49999997, 16777217.0, 2147483646.0, 2147483648.0]
    for col in range(X.shape[1]):
        X[:, col] = np.roll(special, col)
    check(pool, X, dtype=np.float64)


@pytest.mark.parametrize("in_dtype", [np.float32, np.float64])
def test_large_category_ids(in_dtype):
    """float32 cannot tell 2**24 and 2**24 + 1 apart, so float64 input must stay float64 for float32 output."""
    ids = np.tile([2.0**24, 2.0**24 + 1, 5.0], 200)
    X = np.column_stack([ids, np.random.default_rng(7).normal(size=len(ids))])
    pool = CatCTRPool(max_order=1, priors=(1.0,))
    pool.fit_transform(X, (ids == 2.0**24 + 1).astype(np.float64), categorical_cols=[0])
    out = check(pool, X.astype(in_dtype), dtype=np.float32, copy_orig=False)
    assert (out[0] == out[1]).all() == (in_dtype == np.float32)


def test_c_api_layouts_and_errors(pool):
    X = np.column_stack([make_data(np.random.default_rng(6), 700)[0], np.full((700, 2), 9.0)])  # 2 unused columns
    expected = pool.transform(X, device="cpu", dtype=np.float64)
    features = isinstance(pool, FeaturePool)

    def run(data, is_row_major=1, ncol=X.shape[1], out_len=expected.size, gpu=0):
        out = np.empty_like(expected)
        args = [pool._handle, ctypes.c_void_p(data.ctypes.data), 1, ctypes.c_int64(len(X)), ncol, is_row_major, 1, 1]
        args += [ctypes.c_void_p(out.ctypes.data)] + ([ctypes.c_int64(out_len)] if features else []) + [0, 1, gpu]
        _safe_call((_LIB.FLC_FeaturePoolTransformEx if features else _LIB.FLC_CatCTRTransformEx)(*args))
        return out

    np.testing.assert_allclose(run(X), expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(run(np.asfortranarray(X), is_row_major=0), expected, rtol=1e-6, atol=1e-6)
    with pytest.raises(FalcataError, match="ncol"):
        run(X, ncol=3)
    for gpu in (-1, 4096):
        with pytest.raises(FalcataError, match="gpu_device_id"):
            run(X, gpu=gpu)
    if features:
        with pytest.raises(FalcataError, match="out_len"):
            run(X, out_len=expected.size - 1)
    with pytest.raises(ValueError, match="gpu_device_id"):
        pool.transform(X, device="cuda", gpu_device_id=2**32)
    np.testing.assert_allclose(run(X), expected, rtol=1e-6, atol=1e-6)  # an error leaves nothing behind
