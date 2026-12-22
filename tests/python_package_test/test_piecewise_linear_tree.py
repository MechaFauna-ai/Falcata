import os

import numpy as np
import pytest

import falcata as flc

CUDA_ENABLED = os.environ.get("TASK", "") == "cuda"
DEVICES = ["cpu", "cuda"] if CUDA_ENABLED else ["cpu"]


def _make_hinge_smooth_data(n=3000, seed=42):
    """Smooth piecewise-linear ground truth: strong linear slope on x0 + sharp hinge on x1
    + smooth quadratic curvature on x2. Standard constant-leaf splitting wastes splits chasing
    3*x0 while GBDT-PL places splits at the hinge x1=0 and curvature knots."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2.0, 2.0, size=(n, 6)).astype(np.float64)
    y = 3.0 * X[:, 0] + 2.0 * np.abs(X[:, 1]) + 0.8 * (X[:, 2] ** 2) - 1.5 * X[:, 3] + 0.05 * rng.standard_normal(n)
    return X, y


@pytest.mark.parametrize("device", DEVICES)
def test_gbdt_pl_outperforms_constant_and_posthoc_linear_on_hinge(device):
    X, y = _make_hinge_smooth_data(n=3000, seed=42)
    X_tr, y_tr = X[:2000], y[:2000]
    X_te, y_te = X[2000:], y[2000:]

    base = {
        "objective": "regression",
        "device_type": device,
        "num_leaves": 4,
        "min_data_in_leaf": 20,
        "learning_rate": 0.2,
        "linear_lambda": 0.01,
        "verbosity": -1,
        "seed": 7,
        "num_threads": 4,
    }
    # 1. Standard piecewise-constant GBDT
    bst_const = flc.train(base, flc.Dataset(X_tr, label=y_tr), num_boost_round=15)
    rmse_const = float(np.sqrt(np.mean((bst_const.predict(X_te) - y_te) ** 2)))

    # 2. Post-hoc linear_tree (constant-leaf split criterion, linear leaf refit)
    bst_posthoc = flc.train(
        dict(base, linear_tree=True, linear_split_gain=False),
        flc.Dataset(X_tr, label=y_tr, params={"linear_tree": True}),
        num_boost_round=15,
    )
    rmse_posthoc = float(np.sqrt(np.mean((bst_posthoc.predict(X_te) - y_te) ** 2)))

    # 3. GBDT-PL (split-time piecewise-linear split gain)
    bst_pl = flc.train(
        dict(base, linear_tree=True, linear_split_gain=True, linear_pl_max_features=5),
        flc.Dataset(X_tr, label=y_tr, params={"linear_tree": True}),
        num_boost_round=15,
    )
    rmse_pl = float(np.sqrt(np.mean((bst_pl.predict(X_te) - y_te) ** 2)))

    # GBDT-PL must substantially beat both constant GBDT and post-hoc linear trees at shallow leaves
    assert rmse_pl < 0.5 * rmse_const
    assert rmse_pl < 0.85 * rmse_posthoc


@pytest.mark.parametrize("device", DEVICES)
def test_gbdt_pl_binary_categorical_nan_postprune_and_saveload(device):
    rng = np.random.default_rng(11)
    n = 1600
    X = rng.standard_normal((n, 6)).astype(np.float64)
    X[:, 5] = rng.integers(0, 4, size=n).astype(np.float64)
    X[::23, 2] = np.nan
    logits = 1.5 * X[:, 0] + 1.2 * np.abs(X[:, 1]) + np.where(X[:, 5] >= 2, 1.0, -1.0)
    y = (logits + 0.3 * rng.standard_normal(n) > 0.5).astype(np.float64)

    dtr = flc.Dataset(X[:1200], label=y[:1200], categorical_feature=[5], params={"linear_tree": True})
    params = {
        "objective": "binary",
        "linear_tree": True,
        "linear_split_gain": True,
        "linear_pl_max_features": 4,
        "linear_lambda": 0.1,
        "post_prune_gamma": 0.05,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction_bynode": 0.8,
        "device_type": device,
        "num_leaves": 10,
        "min_data_in_leaf": 15,
        "learning_rate": 0.1,
        "verbosity": -1,
        "seed": 33,
        "num_threads": 4,
    }
    bst = flc.train(params, dtr, num_boost_round=15)
    probs = bst.predict(X[1200:])
    assert np.all(np.isfinite(probs))
    acc = float(np.mean((probs >= 0.5) == y[1200:]))
    assert acc > 0.80

    # Save/load round-trip preserves exact linear-leaf predictions
    loaded = flc.Booster(model_str=bst.model_to_string())
    np.testing.assert_allclose(loaded.predict(X[1200:]), probs, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA parity test requires TASK=cuda")
@pytest.mark.parametrize("max_basis", [1, 5])
def test_gbdt_pl_cpu_cuda_exact_parity(max_basis):
    X, y = _make_hinge_smooth_data(n=1500, seed=77)
    X[:, 5] = np.floor((X[:, 5] + 2.0) * 1.25).clip(0, 4)  # categorical column
    X[::31, 3] = np.nan

    common = {
        "objective": "regression",
        "linear_tree": True,
        "linear_split_gain": True,
        "linear_pl_max_features": max_basis,
        "linear_lambda": 0.05,
        "lambda_l2": 0.1,
        "num_leaves": 8,
        "min_data_in_leaf": 15,
        "learning_rate": 0.12,
        "quant_mode": "none",
        "deterministic": True,
        "verbosity": -1,
        "seed": 19,
        "num_threads": 4,
    }
    d_cpu = flc.Dataset(X, label=y, categorical_feature=[5], params={"linear_tree": True, "device_type": "cpu"})
    d_gpu = flc.Dataset(X, label=y, categorical_feature=[5], params={"linear_tree": True, "device_type": "cuda"})
    bst_cpu = flc.train(dict(common, device_type="cpu"), d_cpu, num_boost_round=10)
    bst_gpu = flc.train(dict(common, device_type="cuda"), d_gpu, num_boost_round=10)

    p_cpu = bst_cpu.predict(X)
    p_gpu = bst_gpu.predict(X)
    assert np.max(np.abs(p_cpu - p_gpu)) < 1e-3
    assert float(np.corrcoef(p_cpu, p_gpu)[0, 1]) > 0.99999


def test_gbdt_pl_validation_errors():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 4))
    y = rng.standard_normal(200)

    # Requires linear_tree=True
    with pytest.raises(flc.basic.FalcataError, match="linear_tree=true"):
        flc.train(
            {"objective": "regression", "linear_split_gain": True, "verbosity": -1},
            flc.Dataset(X, label=y),
            num_boost_round=2,
        )

    # linear_pl_max_features out of [1, 12]
    for bad_k in [0, 13]:
        with pytest.raises(flc.basic.FalcataError, match="linear_pl_max_features"):
            flc.train(
                {
                    "objective": "regression",
                    "linear_tree": True,
                    "linear_split_gain": True,
                    "linear_pl_max_features": bad_k,
                    "verbosity": -1,
                },
                flc.Dataset(X, label=y, params={"linear_tree": True}),
                num_boost_round=2,
            )

    # Incompatible with honest=True
    with pytest.raises(flc.basic.FalcataError, match="honest"):
        flc.train(
            {
                "objective": "regression",
                "linear_tree": True,
                "linear_split_gain": True,
                "honest": True,
                "verbosity": -1,
            },
            flc.Dataset(X, label=y, params={"linear_tree": True}),
            num_boost_round=2,
        )
