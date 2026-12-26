"""FLC_ManyTargetImportance: importances of many regression targets over one shared feature matrix."""

import os

import numpy as np
import pytest

import falcata as flc

DEVICES = ["cpu"] + (["cuda"] if os.environ.get("TASK") == "cuda" else [])


def _run(X, Y, params, self_feature=None, sparse=False):
    if sparse:
        Y = pytest.importorskip("scipy.sparse").csc_matrix(Y)
    return flc.many_target_importance(X, Y, params, self_feature=self_feature)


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
@pytest.mark.parametrize("rows", [300, 40000])
def test_one_full_tree_matches_an_exhaustive_search(device, rows):
    """All rows, all features, one depth-1 tree: the split and nothing else must carry the importance.

    From 32768 rows on, CUDA scans features with few distinct values by tiles of rows; the last two features have more.
    """
    X, Y, _ = _count_data(rows=rows, features=12, targets=40)
    X[:, 10:] += np.random.default_rng(1).integers(0, 1000, size=(rows, 2)) / 1000
    p = {
        "boosting": "gbdt",
        "num_iterations": 1,
        "max_depth": 1,
        "feature_fraction_bynode": 1.0,
        "bagging_fraction": 1.0,
    }
    imp, _ = _run(X, Y, dict(p, device_type=device))
    centred = Y.astype(np.float64) - Y.mean(axis=0, dtype=np.float64)
    gains = np.zeros((X.shape[1], Y.shape[1]))
    for f in range(X.shape[1]):
        order = np.argsort(X[:, f], kind="stable")
        cut = np.flatnonzero(np.diff(X[order, f]) > 0)  # a split falls after the last row of each value but the largest
        left = np.cumsum(centred[order], axis=0)[cut]
        n_left = (cut + 1.0)[:, None]
        gains[f] = (left**2 * (1 / n_left + 1 / (rows - n_left))).max(axis=0)
    for t in range(Y.shape[1]):
        assert np.count_nonzero(imp[t]) == 1
        np.testing.assert_allclose(gains[int(imp[t].argmax()), t], gains[:, t].max(), rtol=1e-4)


@pytest.mark.skipif(os.environ.get("TASK") != "cuda", reason="needs CUDA")
@pytest.mark.parametrize("params", [BOOST, FOREST], ids=["boost", "forest"])
@pytest.mark.parametrize("rows", [600, 40000])
def test_cuda_agrees_with_cpu_as_well_as_two_seeds_agree(params, rows):
    if params is FOREST and rows > 600:
        pytest.skip("the CUDA forest keeps a tree in shared memory, which bounds the rows")
    X, Y, _ = _count_data(rows=rows)
    if rows > 600:
        params = dict(params, num_iterations=60)
    cpu, cpu_trees = _run(X, Y, dict(params, device_type="cpu", seed=0))
    cpu2, _ = _run(X, Y, dict(params, device_type="cpu", seed=1))
    gpu, gpu_trees = _run(X, Y, dict(params, device_type="cuda", seed=0))
    noise = np.corrcoef(cpu.ravel(), cpu2.ravel())[0, 1]
    assert np.corrcoef(cpu.ravel(), gpu.ravel())[0, 1] > noise - 0.01
    assert abs(gpu_trees.mean() / cpu_trees.mean() - 1) < 0.1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("params", [BOOST, FOREST], ids=["boost", "forest"])
def test_repeats_equal_copies_of_the_targets(device, params):
    X, Y, _ = _count_data()
    own = np.arange(Y.shape[1]) % (X.shape[1] + 1) - 1
    p = dict(params, device_type=device, seed=5)
    copies, copy_trees = _run(X, np.hstack([Y] * 3), p, self_feature=np.tile(own, 3))
    copies = copies.reshape(3, Y.shape[1], X.shape[1])
    mean, trees = _run(X, Y, dict(p, num_repeats=3), self_feature=own, sparse=True)
    np.testing.assert_allclose(mean, copies.mean(axis=0), rtol=1e-5, atol=1e-9)
    np.testing.assert_array_equal(trees, copy_trees.reshape(3, -1).sum(axis=0))
    assert not np.array_equal(copies[0], copies[1])


def test_bad_input_is_rejected():
    X, Y, _ = _count_data()
    with pytest.raises(flc.basic.FalcataError, match="Unknown parameter"):
        _run(X, Y, dict(BOOST, no_such_parameter=1))
    with pytest.raises(flc.basic.FalcataError, match="max_depth"):
        _run(X, Y, dict(BOOST, max_depth=9))
    with pytest.raises(flc.basic.FalcataError, match="num_repeats"):
        _run(X, Y, dict(BOOST, num_repeats=0))
    with pytest.raises(flc.basic.FalcataError, match="max_concurrent_targets"):
        _run(X, Y, dict(BOOST, max_concurrent_targets=-1))
    with pytest.raises(ValueError, match="same rows"):
        _run(X[1:], Y, BOOST)
    X[0, 0] = np.nan
    with pytest.raises(flc.basic.FalcataError, match="NaN"):
        _run(X, Y, BOOST)
