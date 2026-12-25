"""FLC_ManyTargetImportance: importances of many regression targets over one shared feature matrix."""

import ctypes
import os

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _LIB, _safe_call

DEVICES = ["cpu"] + (["cuda"] if os.environ.get("TASK") == "cuda" else [])


def _run(X, Y, params, self_feature=None, sparse=False):
    sp = pytest.importorskip("scipy.sparse")
    X = np.ascontiguousarray(X, dtype=np.float32)
    f32, i32, i64 = (ctypes.POINTER(t) for t in (ctypes.c_float, ctypes.c_int32, ctypes.c_int64))
    if sparse:
        C = sp.csc_matrix(Y.astype(np.float32))
        values, indptr, indices = C.data, C.indptr.astype(np.int64), C.indices.astype(np.int32)
    else:
        values, indptr, indices = np.asfortranarray(Y, dtype=np.float32), None, None
    own = None if self_feature is None else np.asarray(self_feature, dtype=np.int32)
    out = np.empty((Y.shape[1], X.shape[1]), dtype=np.float32)
    trees = np.empty(Y.shape[1], dtype=np.int32)

    def ptr(a, t):
        return None if a is None else a.ctypes.data_as(t)

    _safe_call(
        _LIB.FLC_ManyTargetImportance(
            ptr(X, f32),
            ctypes.c_int32(X.shape[0]),
            ctypes.c_int32(X.shape[1]),
            ptr(values, f32),
            ptr(indptr, i64),
            ptr(indices, i32),
            ctypes.c_int32(Y.shape[1]),
            ptr(own, i32),
            " ".join(f"{k}={v}" for k, v in params.items()).encode(),
            ptr(out, f32),
            ptr(trees, i32),
        )
    )
    return out, trees


def _count_data(rows=600, features=40, targets=70, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.poisson(rng.uniform(0.3, 2.0, size=features), size=(rows, features)).astype(np.float32)
    driver = rng.permutation(np.repeat(np.arange(features), 2))[:targets]
    Y = rng.poisson(0.2 + 1.5 * X[:, driver]).astype(np.float32)
    return X, Y, driver


BOOST = {"boosting": "gbdt", "num_iterations": 400, "learning_rate": 0.05, "feature_fraction_bynode": 0.3}
FOREST = {"boosting": "rf", "num_iterations": 100, "feature_fraction_bynode": 0.3}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("params", [BOOST, FOREST], ids=["boost", "forest"])
def test_finds_the_driver_and_is_deterministic(device, params):
    X, Y, driver = _count_data()
    p = dict(params, device_type=device, seed=3)
    imp, trees = _run(X, Y, p)
    assert (imp.argmax(axis=1) == driver).mean() > 0.95
    np.testing.assert_allclose(imp.sum(axis=1), trees if params is BOOST else 1.0, rtol=1e-4)
    again, trees_again = _run(X, Y, p, sparse=True)
    np.testing.assert_array_equal(imp, again)
    np.testing.assert_array_equal(trees, trees_again)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("params", [BOOST, FOREST], ids=["boost", "forest"])
def test_a_target_never_explains_itself(device, params):
    X, _, _ = _count_data(features=33)
    imp, _ = _run(X, X, dict(params, device_type=device), self_feature=np.arange(33))
    assert np.all(np.diag(imp) == 0)
    assert np.all(imp.sum(axis=1) > 0)


@pytest.mark.parametrize("device", DEVICES)
def test_one_full_tree_matches_an_exhaustive_search(device):
    """All rows, all features, one depth-1 tree: the split and nothing else must carry the importance."""
    X, Y, _ = _count_data(rows=300, features=12, targets=40)
    p = {
        "boosting": "gbdt",
        "num_iterations": 1,
        "max_depth": 1,
        "feature_fraction_bynode": 1.0,
        "bagging_fraction": 1.0,
    }
    imp, _ = _run(X, Y, dict(p, device_type=device))
    for t in range(Y.shape[1]):
        y = Y[:, t] - Y[:, t].mean()
        gains = [
            max(
                (
                    y[X[:, f] <= v].sum() ** 2 * (1 / (X[:, f] <= v).sum() + 1 / (X[:, f] > v).sum())
                    for v in np.unique(X[:, f])[:-1]
                ),
                default=0.0,
            )
            for f in range(X.shape[1])
        ]
        assert np.count_nonzero(imp[t]) == 1
        np.testing.assert_allclose(gains[int(imp[t].argmax())], max(gains), rtol=1e-4)


@pytest.mark.skipif(os.environ.get("TASK") != "cuda", reason="needs CUDA")
@pytest.mark.parametrize("params", [BOOST, FOREST], ids=["boost", "forest"])
def test_cuda_agrees_with_cpu_as_well_as_two_seeds_agree(params):
    X, Y, _ = _count_data()
    cpu, cpu_trees = _run(X, Y, dict(params, device_type="cpu", seed=0))
    cpu2, _ = _run(X, Y, dict(params, device_type="cpu", seed=1))
    gpu, gpu_trees = _run(X, Y, dict(params, device_type="cuda", seed=0))
    noise = np.corrcoef(cpu.ravel(), cpu2.ravel())[0, 1]
    assert np.corrcoef(cpu.ravel(), gpu.ravel())[0, 1] > noise - 0.01
    assert abs(gpu_trees.mean() / cpu_trees.mean() - 1) < 0.1


def test_bad_input_is_rejected():
    X, Y, _ = _count_data()
    with pytest.raises(flc.basic.FalcataError, match="Unknown parameter"):
        _run(X, Y, dict(BOOST, no_such_parameter=1))
    with pytest.raises(flc.basic.FalcataError, match="max_depth"):
        _run(X, Y, dict(BOOST, max_depth=9))
    X[0, 0] = np.nan
    with pytest.raises(flc.basic.FalcataError, match="NaN"):
        _run(X, Y, BOOST)
