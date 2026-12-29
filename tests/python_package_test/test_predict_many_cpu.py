"""``falcata.predict_many`` on the CPU (``FLC_BoostersPredictForMat``)."""

import ctypes

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _LIB, FalcataError


@pytest.fixture(scope="module")
def boosters():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((800, 5))
    X[rng.random(X.shape) < 0.05] = np.nan
    X[:, 4] = rng.integers(0, 6, 800)
    y = np.nan_to_num(X[:, 0]) + (X[:, 4] == 2)
    base = {"device_type": "cpu", "verbose": -1, "num_leaves": 15, "num_threads": 2}

    def train(label, **params):
        ds = flc.Dataset(X, label=label, categorical_feature=[4])
        return flc.train({**base, **params}, ds, num_boost_round=12)

    return [
        train(y, objective="regression"),
        train(y > 0, objective="binary"),
        train(np.digitize(y, [-0.5, 0.5]), objective="multiclass", num_class=3),
        train(y > 0, objective="binary", boosting="rf", bagging_freq=1, bagging_fraction=0.6),
        train(y, objective="regression", boosting="dart"),
        train(y, objective="regression", linear_tree=True),
    ]


@pytest.mark.parametrize("num_threads", [1, 4])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("raw_score", [False, True])
def test_matches_predict(boosters, dtype, raw_score, num_threads):
    rng = np.random.default_rng(1)
    jobs, data, starts, nums = [], [], [], []
    # one large job among many small ones, so both schedules run
    for i, nrow in enumerate([30000, 0, 1, 3, 4, 65, 700] * 6):
        x = rng.standard_normal((nrow, 5)).astype(dtype)
        x[:, 4] = rng.integers(0, 8, nrow)
        jobs.append(boosters[i % len(boosters)])
        data.append(np.asfortranarray(x) if i % 2 else x)
        starts.append(i % 3)
        nums.append([None, 5, -1][i % 3])
    out = flc.predict_many(
        jobs,
        data,
        start_iteration=starts,
        num_iteration=nums,
        raw_score=raw_score,
        device="cpu",
        num_threads=num_threads,
    )
    assert len(out) == len(jobs)
    for b, x, s, n, got in zip(jobs, data, starts, nums, out, strict=True):
        if len(x) == 0:
            assert got.shape[0] == 0
            continue
        want = b.predict(x, start_iteration=s, num_iteration=n, raw_score=raw_score, device="cpu")
        np.testing.assert_array_equal(got, want)


def test_shared_input_and_views(boosters):
    x = np.random.default_rng(2).standard_normal((50, 10))
    view = x[::2, ::2]
    for data in (view, view.astype(np.int64)):
        out = flc.predict_many(boosters, data, device="cpu")
        for b, got in zip(boosters, out, strict=True):
            np.testing.assert_array_equal(got, b.predict(data.copy(), device="cpu"))
    assert flc.predict_many([], x, device="cpu") == []


def test_num_threads_stays_local_to_the_call(boosters):
    get_default = getattr(_LIB, "OMP_GET_DEFAULT_NUM_THREADS", None)
    set_threads = getattr(_LIB, "OMP_SET_NUM_THREADS", None)
    if get_default is None or set_threads is None:
        pytest.skip("this build does not export OMP_GET_DEFAULT_NUM_THREADS")
    get_default.restype = ctypes.c_int
    set_threads.argtypes = [ctypes.c_int]
    prev = get_default()
    try:
        set_threads(2)
        assert get_default() == 2
        flc.predict_many(boosters, np.zeros((8, 5)), device="cpu", num_threads=5)
        assert get_default() == 2
    finally:
        set_threads(prev)


def test_default_device_falls_back_to_cpu(boosters, monkeypatch):
    monkeypatch.setattr(flc.basic, "_cuda_predictor_usable", lambda: False)
    monkeypatch.setattr(flc.basic, "_has_metal_predictor", lambda: False)
    x = np.random.default_rng(3).standard_normal((20, 5))
    (got,) = flc.predict_many([boosters[0]], x)
    np.testing.assert_array_equal(got, boosters[0].predict(x, device="cpu"))
    with pytest.raises(FalcataError, match="CUDA"):
        flc.predict_many([boosters[0]], x, device="cuda")
    for device_type in ("cuda", " CUDA"):
        with pytest.raises(FalcataError, match="device_type='cuda' was requested"):
            flc.predict_many([boosters[0]], x, device_type=device_type)


def test_errors(boosters):
    x = np.zeros((8, 5))
    with pytest.raises(FalcataError, match="number of features"):
        flc.predict_many([boosters[0]] * 3, [x, x[:, :4], x], device="cpu")
    with pytest.raises(ValueError, match="'cpu'"):
        flc.predict_many([boosters[0]], x, device="tpu")

    class DeviceArray:
        __cuda_array_interface__ = {"shape": (8, 5), "typestr": "<f4", "data": (0, False), "version": 3}

    with pytest.raises(ValueError, match="device='cpu'"):
        flc.predict_many([boosters[0]], DeviceArray(), device="cpu")


def test_c_api_argument_checks(boosters):
    x = np.zeros((2, 5))
    out = np.empty(2)
    length = (ctypes.c_int64 * 1)()

    def call(
        num_jobs=1,
        handle=boosters[0]._handle.value,
        data=x.ctypes.data,
        dtype=1,
        nrow=2,
        predict_type=0,
        result=out.ctypes.data,
    ):
        return _LIB.FLC_BoostersPredictForMat(
            ctypes.c_int(num_jobs),
            (ctypes.c_void_p * 1)(handle),
            (ctypes.c_void_p * 1)(data),
            ctypes.c_int(dtype),
            (ctypes.c_int32 * 1)(nrow),
            (ctypes.c_int32 * 1)(5),
            (ctypes.c_int * 1)(1),
            ctypes.c_int(predict_type),
            (ctypes.c_int * 1)(0),
            (ctypes.c_int * 1)(-1),
            None,
            (ctypes.c_void_p * 1)(result),
            length,
        )

    assert call() == 0
    assert length[0] == 2
    assert call(num_jobs=0) == 0
    for bad in (
        {"num_jobs": -1},
        {"handle": None},
        {"data": None},
        {"dtype": 2},
        {"nrow": -1},
        {"predict_type": 2},
        {"result": None},
    ):
        assert call(**bad) == -1, bad


def test_bad_jobs_in_a_threaded_batch_raise(boosters):
    x = np.zeros((2000, 3))  # wrong number of columns
    with pytest.raises(FalcataError, match="number of features"):
        flc.predict_many([boosters[0]] * 64, [x] * 64, device="cpu", num_threads=4)
