"""GPU projections preserve the CPU contract across layouts and special values."""

import os
import warnings

import numpy as np
import pytest

import falcata as flc

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="requires a queued CUDA GPU job")


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int16])
@pytest.mark.parametrize("layout", ["C", "F", "columns", "reversed"])
def test_cupy_projection_matches_cpu(dtype, layout):
    rng = np.random.default_rng(4)
    fitted = rng.normal(size=(19, 8)).astype(np.float32)
    pool = flc.ObliquePool(num_projections=17, density=3.0, seed=7).fit(fitted)
    host = (fitted * 3).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        host[0, 2] = np.nan
        host[1, pool.feature_idx_[0][0]] = np.inf
        host[2, 1] = -np.inf
        pool.weights_[0][0] = 0.0
    device = cp.asarray(host)
    if layout == "F":
        device = cp.asfortranarray(device)
    elif layout == "columns":
        device = cp.repeat(device, 2, axis=1)[:, ::2]
    elif layout == "reversed":
        device = cp.asarray(host[::-1].copy())[::-1]
    with np.errstate(invalid="ignore"):
        expected = pool.transform(host)
    actual = pool.transform(device)
    np.testing.assert_allclose(cp.asnumpy(actual), expected, rtol=2e-5, atol=2e-6, equal_nan=True)
    repeated = pool.transform(device)
    assert bool(cp.all((actual == repeated) | (cp.isnan(actual) & cp.isnan(repeated))).item())


def test_cupy_projection_metadata_upload_count_is_bounded(monkeypatch):
    data = np.random.default_rng(2).normal(size=(256, 32)).astype(np.float32)
    pool = flc.ObliquePool(num_projections=256, seed=3).fit(data)
    device = cp.asarray(data)
    original = cp.asarray
    uploads = []

    def track(data, *args, **kwargs):
        if isinstance(data, np.ndarray):
            uploads.append(data.nbytes)
        return original(data, *args, **kwargs)

    monkeypatch.setattr(cp, "asarray", track)
    pool.transform(device)
    assert len(uploads) <= 5


def test_cupy_empty_projection_batch():
    pool = flc.ObliquePool(num_projections=7).fit(np.ones((4, 3), dtype=np.float32))
    result = pool.transform(cp.empty((0, 3), dtype=cp.float64))
    assert result.shape == (0, 10)
    assert result.dtype == cp.float64


@pytest.mark.parametrize("invalid", ["weights", "index", "center"])
def test_cupy_rejects_inconsistent_projection_metadata(invalid):
    host = np.ones((4, 3), dtype=np.float32)
    pool = flc.ObliquePool(num_projections=7).fit(host)
    if invalid == "weights":
        pool.weights_[0] = pool.weights_[0][:-1]
    elif invalid == "index":
        pool.feature_idx_[0][0] = 3
    else:
        pool.center_ = pool.center_[:-1]
    with pytest.raises(ValueError, match="metadata"):
        pool.transform(cp.asarray(host))


@pytest.mark.parametrize("sample_rows", [100_000, 64])
def test_cupy_fit_draws_the_numpy_pool(sample_rows):
    # fit() on a CuPy matrix used to call cupy.nanpercentile, which CuPy does not have (AttributeError)
    rng = np.random.default_rng(11)
    host = rng.normal(size=(300, 6)).astype(np.float32)
    host[rng.random(host.shape) < 0.2] = np.nan
    host[:, 3] = 2.5  # constant: iqr 0, scale 1
    host[:, 5] = np.nan  # all missing: center 0
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = flc.ObliquePool(num_projections=9, seed=5, sample_rows=sample_rows).fit(host)
        actual = flc.ObliquePool(num_projections=9, seed=5, sample_rows=sample_rows).fit(cp.asarray(host))
    np.testing.assert_array_equal(actual.center_, expected.center_)
    np.testing.assert_array_equal(actual.scale_, expected.scale_)
    for got, want in zip(actual.feature_idx_ + actual.weights_, expected.feature_idx_ + expected.weights_, strict=True):
        np.testing.assert_array_equal(got, want)
    np.testing.assert_allclose(
        cp.asnumpy(actual.transform(cp.asarray(host))), expected.transform(host), rtol=2e-5, atol=2e-6, equal_nan=True
    )


def test_cupy_transform_uses_native_cuda_without_cupy_jit():
    # Ensure the Python CuPy ElementwiseKernel fallback is gone and native CUDA handles transforms.
    import falcata.oblique as oblique_mod  # noqa: PLC0415

    assert not hasattr(oblique_mod, "_cupy_projection_kernel")
    assert not hasattr(oblique_mod, "_fill_cupy_projections")

    rng = np.random.default_rng(21)
    host = rng.normal(size=(128, 32)).astype(np.float32)
    host[0, 5] = np.nan
    pool = flc.ObliquePool(num_projections=64, density=3.0, seed=13).fit(host)
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        dev_in = cp.asarray(host)
        dev_out = pool.transform(dev_in)
    stream.synchronize()
    np.testing.assert_allclose(cp.asnumpy(dev_out), pool.transform(host), rtol=2e-5, atol=2e-6, equal_nan=True)


def test_cupy_explicit_float16_output_dtype():
    rng = np.random.default_rng(33)
    host = rng.normal(size=(64, 12)).astype(np.float32)
    host[0, 3] = np.nan
    pool = flc.ObliquePool(num_projections=16, density=3.0, seed=7).fit(host)
    dev_out = pool.transform(cp.asarray(host), dtype=cp.float16)
    cpu_out = pool.transform(host, dtype=np.float16)
    assert dev_out.dtype == cp.float16
    assert dev_out.shape == (64, 28)
    np.testing.assert_allclose(cp.asnumpy(dev_out), cpu_out, rtol=2e-3, atol=2e-3, equal_nan=True)


def test_cupy_explicit_int64_output_preserves_original_precision():
    host = np.array([[16_777_217, 33_554_433, 5], [16_777_219, -16_777_217, 10]], dtype=np.int64)
    pool = flc.ObliquePool(num_projections=4, density=2.0, seed=5).fit(host)
    dev_out = pool.transform(cp.asarray(host), dtype=cp.int64)
    assert dev_out.dtype == cp.int64
    assert dev_out.shape == (2, 7)
    np.testing.assert_array_equal(cp.asnumpy(dev_out)[:, :3], host)
