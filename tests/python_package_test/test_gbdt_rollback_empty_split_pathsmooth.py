"""Regression tests for GitHub issues #1383, #1375, and #1378.

- #1383: A failed first update() leaves BoostFromAverage label averages in scores.
- #1375: CUDA commits splits with an empty side under row weights and permissive leaf limits.
- #1378: CPU and CUDA smooth leaves with different row counts under path_smooth, row weights,
  and quantized gradients (both scalar and vector_leaf).
"""

import json
from os import getenv

import numpy as np
import pytest

import falcata as flc

HAS_CUDA = getenv("TASK", "") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint", "stochastic"])
def test_failed_first_update_rolls_back_init_scores_1383(device, tree_mode, quant_mode):
    """After failed first update() calls, fixing metadata and retrying matches a fresh booster bit-for-bit."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1200, 4))
    y0 = X[:, 0] + 10.0 + rng.normal(size=1200)
    y = y0 if tree_mode == "scalar" else np.column_stack([y0, -0.5 * X[:, 1] + 5.0 + rng.normal(size=1200)])
    era = np.repeat(np.arange(12), 100)
    params = {
        "objective": "regression" if tree_mode == "scalar" else "multi_regression",
        "tree_mode": tree_mode,
        "era_split_mode": "mean",
        "device_type": device,
        "quant_mode": quant_mode,
        "verbosity": -1,
        "seed": 1,
        "deterministic": True,
        "num_threads": 1,
    }
    if tree_mode == "vector_leaf":
        params["num_class"] = 2

    data = flc.Dataset(X, y, params=params, free_raw_data=False)
    valid = flc.Dataset(X, y, era=era, params=params, reference=data, free_raw_data=False)
    booster = flc.Booster(params, data)
    booster.add_valid(valid, "valid")
    for _ in range(2):
        with pytest.raises(flc.basic.FalcataError, match="era"):
            booster.update()
    data.set_field("era", era)
    booster.update()
    booster.update()

    fresh_data = flc.Dataset(X, y, era=era, params=params)
    fresh_valid = flc.Dataset(X, y, era=era, params=params, reference=fresh_data)
    fresh = flc.Booster(params, fresh_data)
    fresh.add_valid(fresh_valid, "valid")
    fresh.update()
    fresh.update()

    np.testing.assert_array_equal(booster.predict(X), fresh.predict(X))
    assert booster.eval_valid() == fresh.eval_valid()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "extra",
    [
        {"bagging_freq": 1, "bagging_fraction": 0.75},
        {"feature_fraction_bylevel": 0.5},
        {"boosting": "dart", "drop_rate": 0.2},
    ],
    ids=["bagging", "bylevel", "dart"],
)
def test_failed_first_update_rolls_back_samplers_and_dart_1383(device, extra):
    """Rollback restores bagging_rands_, ColSampler::tree_index_, and DART random_for_drop_."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(600, 6))
    y = X[:, 0] + 10.0 + rng.normal(size=600)
    era = np.repeat(np.arange(6), 100)
    params = {
        "objective": "regression",
        "era_split_mode": "mean",
        "device_type": device,
        "quant_mode": "none",
        "verbosity": -1,
        "seed": 3,
        "deterministic": True,
        "num_threads": 1,
        **extra,
    }
    data = flc.Dataset(X, y, params=params, free_raw_data=False)
    booster = flc.Booster(params, data)
    for _ in range(2):
        with pytest.raises(flc.basic.FalcataError, match="era"):
            booster.update()
    data.set_field("era", era)
    for _ in range(3):
        booster.update()

    fresh_data = flc.Dataset(X, y, era=era, params=params)
    fresh = flc.Booster(params, fresh_data)
    for _ in range(3):
        fresh.update()

    np.testing.assert_array_equal(booster.predict(X), fresh.predict(X))


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA-only regression test")
@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
@pytest.mark.parametrize("seed", [56, 48, 54])
@pytest.mark.parametrize(
    "extra", [{}, {"max_depth": 6}, {"quant_mode": "fixedpoint"}], ids=["selective", "depth6", "quant"]
)
def test_cuda_never_commits_empty_side_splits_1375(tree_mode, seed, extra):
    """CUDA must undo splits that leave an empty side after partitioning, matching CPU UndoEmptySplit."""
    rng = np.random.default_rng(seed)
    n = int(rng.choice([200, 600]))
    X = rng.normal(size=(n, 3))
    X[rng.random(X.shape) < 0.1] = np.nan
    y = rng.integers(0, 3, n)
    weight = rng.uniform(0.1, 3.0, n)
    params = {
        "objective": "multiclass",
        "num_class": 3,
        "tree_mode": tree_mode,
        "device_type": "cuda",
        "quant_mode": "none",
        "extra_trees": True,
        "extra_seed": seed,
        "num_leaves": 60,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "lambda_l2": 0.0,
        "verbosity": -1,
        **extra,
    }
    booster = flc.train(params, flc.Dataset(X, y, weight=weight), 4)
    leaves = booster.predict(X, pred_leaf=True)
    if leaves.ndim == 1:
        leaves = leaves[:, None]
    for i, tree in enumerate(booster.dump_model()["tree_info"]):
        assert len(np.unique(leaves[:, i])) == tree["num_leaves"], (
            f"Empty leaf in tree {i} ({tree_mode}, seed={seed}, extra={extra}): "
            f"{tree['num_leaves']} leaves, {len(np.unique(leaves[:, i]))} occupied"
        )


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA-only regression test")
@pytest.mark.parametrize("seed", range(20))
def test_quantized_path_smooth_scalar_cpu_cuda_parity_1378(seed):
    """Exact #1378 scalar repro across all 20 seeds: CPU and CUDA agree on threshold and smoothed leaves."""
    rng = np.random.default_rng(seed)
    weight = rng.permutation(np.repeat([1.0, 2.0, 4.0], [120, 60, 60]))
    X = rng.integers(0, 20, (240, 1)).astype(float)
    y = X[:, 0] * 0.3 + rng.normal(size=240)
    models = {}
    preds = {}
    for device in ("cpu", "cuda"):
        params = {
            "objective": "regression",
            "device_type": device,
            "use_quantized_grad": True,
            "quant_mode": "stochastic",
            "num_grad_quant_bins": 4,
            "num_leaves": 2,
            "path_smooth": 20.0,
            "min_data_in_leaf": 5,
            "min_sum_hessian_in_leaf": 0,
            "learning_rate": 1.0,
            "boost_from_average": False,
            "verbosity": -1,
            "seed": 0,
            "num_threads": 1,
        }
        booster = flc.train(params, flc.Dataset(X, y, weight=weight), 1)
        models[device] = booster.dump_model()["tree_info"][0]["tree_structure"]
        preds[device] = booster.predict(X)
    assert models["cpu"]["threshold"] == models["cuda"]["threshold"]
    np.testing.assert_allclose(preds["cuda"], preds["cpu"], rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA-only regression test")
@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
@pytest.mark.parametrize("seed", [0, 7, 19, 36, 42])
def test_quantized_path_smooth_uniform_weights_cpu_cuda_parity_1378(tree_mode, seed):
    """Uniform row weights (including .5 tie-breaking seed=36): CPU and CUDA agree for scalar & vector_leaf."""
    rng = np.random.default_rng(seed)
    weight = rng.uniform(0.1, 3.0, 240)
    X = rng.integers(0, 20, (240, 1)).astype(float)
    y0 = X[:, 0] * 0.3 + rng.normal(size=240)
    y = y0 if tree_mode == "scalar" else np.column_stack([y0, -X[:, 0] * 0.2 + rng.normal(size=240)])
    models = {}
    preds = {}
    for device in ("cpu", "cuda"):
        params = {
            "objective": "regression" if tree_mode == "scalar" else "multi_regression",
            "tree_mode": tree_mode,
            "device_type": device,
            "use_quantized_grad": True,
            "quant_mode": "stochastic",
            "num_grad_quant_bins": 4,
            "num_leaves": 2,
            "path_smooth": 20.0,
            "min_data_in_leaf": 5,
            "min_sum_hessian_in_leaf": 0,
            "learning_rate": 1.0,
            "boost_from_average": False,
            "verbosity": -1,
            "seed": 0,
            "num_threads": 1,
        }
        if tree_mode == "vector_leaf":
            params["num_class"] = 2
        booster = flc.train(params, flc.Dataset(X, y, weight=weight), 1)
        models[device] = booster.dump_model()["tree_info"][0]["tree_structure"]
        preds[device] = booster.predict(X)
    assert models["cpu"]["threshold"] == models["cuda"]["threshold"]
    np.testing.assert_allclose(preds["cuda"], preds["cpu"], rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA-only regression test")
def test_cuda_forced_empty_split_falls_back_to_ordinary_1375(tmp_path):
    """Undoing an empty forced split on CUDA falls back to ordinary splits instead of returning a stump."""
    rng = np.random.default_rng(11)
    n = 400
    X = rng.normal(size=(n, 4))
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.5, size=n) > 0.0).astype(float)
    w = rng.uniform(0.1, 3.0, n)
    forced = tmp_path / "forced_empty.json"
    forced.write_text(json.dumps({"feature": 0, "threshold": 1e100}))
    params = {
        "objective": "binary",
        "device_type": "cuda",
        "quant_mode": "none",
        "num_leaves": 16,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "forcedsplits_filename": str(forced),
        "verbosity": -1,
    }
    booster = flc.train(params, flc.Dataset(X, label=y, weight=w), num_boost_round=4)
    leaves = booster.predict(X, pred_leaf=True)
    for i, tree in enumerate(booster.dump_model()["tree_info"]):
        assert tree["num_leaves"] > 1, f"Tree {i} collapsed to a stump after undone forced split"
        assert len(np.unique(leaves[:, i])) == tree["num_leaves"]


def test_cpu_pgbm_quantized_path_smooth_leaf_variance_1378():
    """CPU PGBM leaf variance scales quantized integer Hessians properly when path_smooth > 0."""
    rng = np.random.default_rng(19)
    n = 300
    X = rng.integers(0, 20, size=(n, 3)).astype(float)
    y = 0.5 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(scale=0.8, size=n)
    w = rng.uniform(0.5, 2.0, size=n)
    base = {
        "objective": "regression",
        "device_type": "cpu",
        "pgbm_leaf_variance": True,
        "use_quantized_grad": True,
        "quant_mode": "fixedpoint",
        "num_grad_quant_bins": 4,
        "num_leaves": 8,
        "lambda_l2": 0.0,
        "min_data_in_leaf": 10,
        "verbosity": -1,
        "seed": 0,
        "num_threads": 1,
    }
    b_ps0 = flc.train({**base, "path_smooth": 0.0}, flc.Dataset(X, label=y, weight=w), num_boost_round=3)
    b_ps = flc.train({**base, "path_smooth": 1e-9}, flc.Dataset(X, label=y, weight=w), num_boost_round=3)
    _, var_ps0 = b_ps0.predict_pgbm(X)
    _, var_ps = b_ps.predict_pgbm(X)
    assert np.all(np.isfinite(var_ps))
    assert np.all(var_ps > 0.0)
    # Without h_scale scaling, var_ps would be off by ~scale^2 (~16x for 4 bins).
    np.testing.assert_allclose(var_ps, var_ps0, rtol=1e-2, atol=1e-4)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA-only regression test")
def test_cuda_multiclass_quant_ef_async_retry_matches_sequential_1375(monkeypatch):
    """Concurrent multiclass async retry with quant_mode=fixedpoint (quant_ef) matches sequential CUDA."""
    rng = np.random.default_rng(56)
    n = 200
    X = rng.normal(size=(n, 3))
    X[rng.random(X.shape) < 0.1] = np.nan
    y = rng.integers(0, 3, n)
    w = rng.uniform(0.1, 3.0, n)
    params = {
        "objective": "multiclass",
        "num_class": 3,
        "device_type": "cuda",
        "quant_mode": "fixedpoint",
        "extra_trees": True,
        "extra_seed": 56,
        "num_leaves": 60,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "lambda_l2": 0.0,
        "verbosity": -1,
    }
    b_conc = flc.train(params, flc.Dataset(X, y, weight=w), num_boost_round=4)
    monkeypatch.setenv("FALCATA_PLAN", "multiclass_concurrent:off")
    b_seq = flc.train(params, flc.Dataset(X, y, weight=w), num_boost_round=4)
    np.testing.assert_allclose(b_conc.predict(X), b_seq.predict(X), rtol=1e-12, atol=1e-12)
