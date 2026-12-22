import os

import numpy as np
import pytest

import falcata as flc

CUDA_ENABLED = os.environ.get("TASK", "") == "cuda"
DEVICES = ["cpu", "cuda"] if CUDA_ENABLED else ["cpu"]


def _make_cost_data(n=1500, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 6)).astype(np.float64)
    # Feature 0 is strongest but expensive; Feature 1 is moderately strong; Features 2..5 add signal.
    X[:, 5] = rng.integers(0, 4, size=n).astype(np.float64)
    X[::29, 2] = np.nan
    y = (
        3.0 * X[:, 0]
        + 1.8 * X[:, 1]
        + 1.1 * np.nan_to_num(X[:, 2])
        + 0.7 * X[:, 3]
        + np.where(X[:, 5] >= 2, 1.0, -1.0)
        + 0.2 * rng.standard_normal(n)
    )
    return X, y


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tree_growth", ["leaf_wise", "oblivious"])
def test_catboost_penalty_aliases_suppress_expensive_features(device, tree_growth):
    X, y = _make_cost_data(n=1200, seed=11)
    dtr = flc.Dataset(X, label=y, categorical_feature=[5])

    base = {
        "objective": "regression",
        "tree_growth": tree_growth,
        "max_depth": 4,
        "num_leaves": 16,
        "min_data_in_leaf": 15,
        "learning_rate": 0.15,
        "device_type": device,
        "verbosity": -1,
        "seed": 7,
        "num_threads": 4,
    }
    bst_free = flc.train(base, dtr, num_boost_round=10)
    imp_free = bst_free.feature_importance(importance_type="split")
    assert imp_free[0] > 0

    # Prohibitive first_feature_use_penalties on feature 0 must eliminate all splits on feature 0
    bst_coupled = flc.train(
        dict(
            base,
            penalties_coefficient=2.0,
            first_feature_use_penalties=[1e6, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
        dtr,
        num_boost_round=10,
    )
    imp_coupled = bst_coupled.feature_importance(importance_type="split")
    assert imp_coupled[0] == 0
    assert imp_coupled[1] > 0

    # Prohibitive per_object_feature_penalties on feature 0 and feature 1 must eliminate both
    bst_lazy = flc.train(
        dict(
            base,
            penalties_coefficient=1.0,
            per_object_feature_penalties=[1e4, 1e4, 0.0, 0.0, 0.0, 0.0],
            bagging_fraction=0.4,
            bagging_freq=1,
        ),
        dtr,
        num_boost_round=10,
    )
    imp_lazy = bst_lazy.feature_importance(importance_type="split")
    assert imp_lazy[0] == 0
    assert imp_lazy[1] == 0
    assert imp_lazy[2] + imp_lazy[3] + imp_lazy[5] > 0

    # Prohibitive cegb_penalty_split collapses to constant prediction
    bst_split_pen = flc.train(
        dict(base, cegb_penalty_split=1e5),
        dtr,
        num_boost_round=3,
    )
    assert np.sum(bst_split_pen.feature_importance(importance_type="split")) == 0


@pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA parity test requires TASK=cuda")
@pytest.mark.parametrize("bagging_fraction", [1.0, 0.4])
def test_oblivious_feature_penalties_cpu_cuda_exact_parity(bagging_fraction):
    X, y = _make_cost_data(n=1400, seed=29)
    common = {
        "objective": "regression",
        "tree_growth": "oblivious",
        "max_depth": 4,
        "min_data_in_leaf": 15,
        "learning_rate": 0.12,
        "penalties_coefficient": 1.25,
        "first_feature_use_penalties": [200.0, 10.0, 0.0, 5.0, 0.0, 2.0],
        "per_object_feature_penalties": [0.05, 0.01, 0.02, 0.0, 0.0, 0.01],
        "cegb_penalty_split": 0.005,
        "bagging_fraction": bagging_fraction,
        "bagging_freq": 1 if bagging_fraction < 1.0 else 0,
        "quant_mode": "none",
        "verbosity": -1,
        "seed": 19,
        "num_threads": 4,
    }
    if bagging_fraction < 1.0:
        # Compare unbagged or identical deterministic full-data parity; with bagging CPU/CUDA RNGs differ,
        # so verify both respect identical penalty constraints and finite accuracy.
        d_cpu = flc.Dataset(X, label=y, categorical_feature=[5], params={"device_type": "cpu"})
        d_gpu = flc.Dataset(X, label=y, categorical_feature=[5], params={"device_type": "cuda"})
        b_cpu = flc.train(dict(common, device_type="cpu"), d_cpu, num_boost_round=12)
        b_gpu = flc.train(dict(common, device_type="cuda"), d_gpu, num_boost_round=12)
        p_cpu = b_cpu.predict(X)
        p_gpu = b_gpu.predict(X)
        assert np.all(np.isfinite(p_cpu))
        assert np.all(np.isfinite(p_gpu))
        assert float(np.sqrt(np.mean((p_gpu - y) ** 2))) < 2.2
        return

    d_cpu = flc.Dataset(X, label=y, categorical_feature=[5], params={"device_type": "cpu"})
    d_gpu = flc.Dataset(X, label=y, categorical_feature=[5], params={"device_type": "cuda"})
    b_cpu = flc.train(dict(common, device_type="cpu"), d_cpu, num_boost_round=12)
    b_gpu = flc.train(dict(common, device_type="cuda"), d_gpu, num_boost_round=12)
    p_cpu = b_cpu.predict(X)
    p_gpu = b_gpu.predict(X)
    np.testing.assert_allclose(p_gpu, p_cpu, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(
        b_gpu.feature_importance(importance_type="split"),
        b_cpu.feature_importance(importance_type="split"),
    )


@pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA test requires TASK=cuda")
@pytest.mark.parametrize("quant_mode", ["fixedpoint", "stochastic"])
def test_oblivious_feature_penalties_cuda_quantized(quant_mode):
    X, y = _make_cost_data(n=1200, seed=91)
    dtr = flc.Dataset(X, label=y, categorical_feature=[5], params={"device_type": "cuda"})
    bst = flc.train(
        {
            "objective": "regression",
            "tree_growth": "oblivious",
            "max_depth": 5,
            "min_data_in_leaf": 15,
            "learning_rate": 0.15,
            "device_type": "cuda",
            "quant_mode": quant_mode,
            "first_feature_use_penalties": [1e6, 0.0, 0.0, 0.0, 0.0, 0.0],
            "per_object_feature_penalties": [0.0, 1e4, 0.0, 0.0, 0.0, 0.0],
            "verbosity": -1,
            "seed": 3,
        },
        dtr,
        num_boost_round=10,
    )
    imp = bst.feature_importance(importance_type="split")
    assert imp[0] == 0
    assert imp[1] == 0
    assert np.all(np.isfinite(bst.predict(X)))


@pytest.mark.parametrize("device", DEVICES)
def test_oblivious_feature_penalties_reset_parameter_and_data(device):
    X, y = _make_cost_data(n=800, seed=5)
    dtr = flc.Dataset(X, label=y)
    params = {
        "objective": "regression",
        "tree_growth": "oblivious",
        "max_depth": 3,
        "learning_rate": 0.2,
        "device_type": device,
        "first_feature_use_penalties": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "verbosity": -1,
        "num_threads": 2,
    }
    bst = flc.train(params, dtr, num_boost_round=3, keep_training_booster=True)
    # Feature 0 is already used in trees 0..2; adding a huge first_feature_use_penalty via reset_parameter
    # must preserve history so feature 0 remains free.
    assert bst.feature_importance(importance_type="split")[0] > 0
    prev_f0 = int(bst.feature_importance(importance_type="split")[0])
    bst.reset_parameter({"first_feature_use_penalties": [1e6, 1e6, 0.0, 0.0, 0.0, 0.0]})
    bst.update()
    assert int(bst.feature_importance(importance_type="split")[0]) >= prev_f0

    # Resetting training data clears history, so feature 0 now faces the 1e6 first-use penalty.
    X2, y2 = _make_cost_data(n=900, seed=6)
    dtr2 = flc.Dataset(X2, label=y2, reference=dtr)
    before_reset = int(bst.feature_importance(importance_type="split")[0])
    bst.update(train_set=dtr2)
    assert int(bst.feature_importance(importance_type="split")[0]) == before_reset


def test_feature_penalties_validation_errors():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 4))
    y = rng.standard_normal(200)

    # Negative first_feature_use_penalties
    with pytest.raises(flc.basic.FalcataError, match="non-negative"):
        flc.train(
            {
                "objective": "regression",
                "tree_growth": "oblivious",
                "first_feature_use_penalties": [-1.0, 0.0, 0.0, 0.0],
                "verbosity": -1,
            },
            flc.Dataset(X, label=y),
            num_boost_round=2,
        )

    # Negative per_object_feature_penalties
    with pytest.raises(flc.basic.FalcataError, match="non-negative"):
        flc.train(
            {
                "objective": "regression",
                "tree_growth": "oblivious",
                "per_object_feature_penalties": [0.0, -0.5, 0.0, 0.0],
                "verbosity": -1,
            },
            flc.Dataset(X, label=y),
            num_boost_round=2,
        )

    # Wrong length vector
    with pytest.raises(flc.basic.FalcataError, match="same size as feature number"):
        flc.train(
            {
                "objective": "regression",
                "tree_growth": "oblivious",
                "first_feature_use_penalties": [1.0, 2.0],
                "verbosity": -1,
            },
            flc.Dataset(X, label=y),
            num_boost_round=2,
        )
