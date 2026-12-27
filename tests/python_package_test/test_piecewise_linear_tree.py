import os
import pickle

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
    bst_const = flc.train(base, flc.Dataset(X_tr, label=y_tr), num_boost_round=15)
    rmse_const = float(np.sqrt(np.mean((bst_const.predict(X_te) - y_te) ** 2)))

    bst_posthoc = flc.train(
        dict(base, linear_tree=True, linear_split_gain=False),
        flc.Dataset(X_tr, label=y_tr, params={"linear_tree": True}),
        num_boost_round=15,
    )
    rmse_posthoc = float(np.sqrt(np.mean((bst_posthoc.predict(X_te) - y_te) ** 2)))

    bst_pl = flc.train(
        dict(base, linear_tree=True, linear_split_gain=True, linear_pl_max_features=5),
        flc.Dataset(X_tr, label=y_tr, params={"linear_tree": True}),
        num_boost_round=15,
    )
    rmse_pl = float(np.sqrt(np.mean((bst_pl.predict(X_te) - y_te) ** 2)))

    assert rmse_pl < 0.5 * rmse_const
    assert rmse_pl < 0.85 * rmse_posthoc


@pytest.mark.parametrize("device", DEVICES)
def test_gbdt_pl_binary_categorical_nan_postprune_and_saveload(device, tmp_path):
    rng = np.random.default_rng(11)
    n = 1600
    X = rng.standard_normal((n, 6)).astype(np.float64)
    X[:, 5] = rng.integers(0, 4, size=n).astype(np.float64)
    X[::23, 2] = np.nan
    X[::37, 5] = np.nan
    logits = 1.5 * X[:, 0] + 1.2 * np.abs(X[:, 1]) + np.where(np.isnan(X[:, 5]), 1.8, np.where(X[:, 5] >= 2, 1.0, -1.0))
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
        "feature_fraction": 0.85,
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

    # Text, FALB binary, and pickle round-trips preserve exact linear-leaf predictions
    loaded = flc.Booster(model_str=bst.model_to_string())
    np.testing.assert_allclose(loaded.predict(X[1200:]), probs, rtol=1e-6, atol=1e-6)

    falb_path = tmp_path / f"pl_{device}.falb"
    bst.save_model(str(falb_path))
    loaded_falb = flc.Booster(model_file=str(falb_path))
    np.testing.assert_allclose(loaded_falb.predict(X[1200:]), probs, rtol=1e-6, atol=1e-6)

    loaded_pkl = pickle.loads(pickle.dumps(bst))
    np.testing.assert_allclose(loaded_pkl.predict(X[1200:]), probs, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_gbdt_pl_categorical_missing_bin0_train_predict_agreement(device):
    """Regression test for H1: categorical NaN/negative/OOV (bin 0) must route identically
    in training and prediction, while still separating valid categories from missing."""
    cat_vals = np.array([0.0] * 100 + [1.0] * 100 + [np.nan] * 100, dtype=np.float64)
    X = cat_vals.reshape(-1, 1)
    y = np.array([0.0] * 100 + [0.0] * 100 + [1.0] * 100, dtype=np.float64)

    dtr = flc.Dataset(X, label=y, categorical_feature=[0], params={"linear_tree": True})
    params = {
        "objective": "regression",
        "linear_tree": True,
        "linear_split_gain": True,
        "num_leaves": 2,
        "min_data_in_leaf": 10,
        "learning_rate": 1.0,
        "lambda_l2": 0.0,
        "device_type": device,
        "verbosity": -1,
        "num_threads": 2,
    }
    bst = flc.train(params, dtr, num_boost_round=1, keep_training_booster=True)
    preds = bst.predict(X)
    train_scores = bst._Booster__inner_predict(data_idx=0)
    np.testing.assert_allclose(preds, train_scores, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(preds[:200], 0.0, atol=1e-4)
    np.testing.assert_allclose(preds[200:], 1.0, atol=1e-4)
    # Unseen and negative categories at predict time also route with bin 0 (right)
    unseen = np.array([[-5.0], [999.0]], dtype=np.float64)
    np.testing.assert_allclose(bst.predict(unseen), 1.0, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_gbdt_pl_numerical_twobin_finite_vs_nan_split(device):
    """Regression test for H2: 2-bin numerical feature [0, NaN] must evaluate the final finite
    threshold and cleanly split all finite values left vs NaN right."""
    X = np.array([0.0] * 100 + [np.nan] * 100, dtype=np.float64).reshape(-1, 1)
    y = np.array([0.0] * 100 + [1.0] * 100, dtype=np.float64)
    dtr = flc.Dataset(X, label=y, params={"linear_tree": True})
    bst = flc.train(
        {
            "objective": "regression",
            "linear_tree": True,
            "linear_split_gain": True,
            "num_leaves": 2,
            "min_data_in_leaf": 10,
            "learning_rate": 1.0,
            "lambda_l2": 0.0,
            "device_type": device,
            "verbosity": -1,
            "num_threads": 2,
        },
        dtr,
        num_boost_round=1,
    )
    preds = bst.predict(X)
    np.testing.assert_allclose(preds[:100], 0.0, atol=1e-4)
    np.testing.assert_allclose(preds[100:], 1.0, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_gbdt_pl_subset_bagging_reset_and_postprune_collapse(device):
    """Regression test for C1 (bagging_fraction <= 0.5 subset CopySubrow), M4 (reset_parameter),
    reset_training_data, and actual post_prune_gamma root collapse."""
    rng = np.random.default_rng(123)
    X = rng.standard_normal((1200, 4)).astype(np.float64)
    y = 2.0 * X[:, 0] + np.abs(X[:, 1]) + 0.1 * rng.standard_normal(1200)
    w = rng.uniform(0.5, 2.0, size=1200)

    dtr = flc.Dataset(X, label=y, weight=w, params={"linear_tree": True})
    params = {
        "objective": "regression",
        "linear_tree": True,
        "linear_split_gain": True,
        "bagging_fraction": 0.4,
        "bagging_freq": 1,
        "num_leaves": 6,
        "min_data_in_leaf": 20,
        "learning_rate": 0.2,
        "device_type": device,
        "seed": 5,
        "verbosity": -1,
        "num_threads": 4,
    }
    bst = flc.train(params, dtr, num_boost_round=10, keep_training_booster=True)
    preds = bst.predict(X)
    assert np.all(np.isfinite(preds))
    assert float(np.sqrt(np.mean((preds - y) ** 2))) < 0.7

    # M4: toggle linear_split_gain off then back on via reset_parameter without re-specifying linear_tree
    bst.reset_parameter({"linear_split_gain": False})
    bst.update()
    bst.reset_parameter({"linear_split_gain": True})
    bst.update()
    assert bst.current_iteration() == 12

    # Reset training data to a larger dataset (verifies cache invalidation)
    X2 = rng.standard_normal((1600, 4)).astype(np.float64)
    y2 = 2.0 * X2[:, 0] + np.abs(X2[:, 1]) + 0.1 * rng.standard_normal(1600)
    dtr2 = flc.Dataset(X2, label=y2, reference=dtr, params={"linear_tree": True})
    bst.update(train_set=dtr2)
    assert np.all(np.isfinite(bst.predict(X2)))

    # Huge post_prune_gamma collapses trees cleanly to single-leaf roots
    bst_pruned = flc.train(
        dict(params, bagging_fraction=1.0, bagging_freq=0, post_prune_gamma=1e9),
        flc.Dataset(X[:400], label=y[:400], params={"linear_tree": True}),
        num_boost_round=2,
    )
    for t in bst_pruned.dump_model()["tree_info"]:
        assert "leaf_value" in t["tree_structure"]


def test_gbdt_pl_cpu_goss_and_multiclass():
    rng = np.random.default_rng(55)
    X = rng.standard_normal((800, 4)).astype(np.float64)
    y_reg = 1.5 * X[:, 0] + np.abs(X[:, 1]) + 0.1 * rng.standard_normal(800)
    bst_goss = flc.train(
        {
            "objective": "regression",
            "data_sample_strategy": "goss",
            "top_rate": 0.2,
            "other_rate": 0.1,
            "linear_tree": True,
            "linear_split_gain": True,
            "num_leaves": 6,
            "learning_rate": 0.15,
            "device_type": "cpu",
            "verbosity": -1,
            "num_threads": 2,
        },
        flc.Dataset(X, label=y_reg, params={"linear_tree": True}),
        num_boost_round=12,
    )
    assert np.all(np.isfinite(bst_goss.predict(X)))

    y_mc = np.where(X[:, 0] + X[:, 1] > 0.7, 2, np.where(X[:, 0] - X[:, 1] < -0.5, 1, 0))
    for dev in DEVICES:
        bst_mc = flc.train(
            {
                "objective": "multiclass",
                "num_class": 3,
                "linear_tree": True,
                "linear_split_gain": True,
                "num_leaves": 6,
                "learning_rate": 0.15,
                "device_type": dev,
                "verbosity": -1,
                "num_threads": 2,
            },
            flc.Dataset(X, label=y_mc, params={"linear_tree": True}),
            num_boost_round=6,
        )
        probs = bst_mc.predict(X)
        assert probs.shape == (800, 3)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)


@pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA parity test requires TASK=cuda")
@pytest.mark.parametrize("max_basis", [1, 5])
def test_gbdt_pl_cpu_cuda_parity_and_structure(max_basis):
    X, y = _make_hinge_smooth_data(n=1500, seed=77)
    X[:, 5] = np.floor((X[:, 5] + 2.0) * 1.25).clip(0, 4)
    X[::31, 3] = np.nan
    X[::41, 5] = np.nan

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
    assert np.max(np.abs(p_cpu - p_gpu)) < 1e-6
    # Verify matching tree structure (root split feature and leaf counts)
    m_cpu = bst_cpu.dump_model()["tree_info"]
    m_gpu = bst_gpu.dump_model()["tree_info"]
    for tc, tg in zip(m_cpu, m_gpu, strict=True):
        assert tc["num_leaves"] == tg["num_leaves"]
        assert tc["tree_structure"].get("split_feature") == tg["tree_structure"].get("split_feature")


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

    # Incompatible options must raise explicitly rather than being silently ignored
    bad_cases = [
        ({"honest": True}, "honest"),
        ({"monotone_constraints": [1, 0, 0, 0]}, "monotone_constraints"),
        ({"interaction_constraints": [[0, 1], [2, 3]]}, "interaction_constraints"),
        ({"trees_per_gradient": 2}, "trees_per_gradient"),
        ({"lambda_l1": 1.0}, "lambda_l1"),
        ({"path_smooth": 1.0}, "path_smooth"),
        ({"extra_trees": True}, "extra_trees"),
        ({"cegb_penalty_split": 1.0}, "CEGB"),
        ({"feature_contri": [1.0, 0.5, 1.0, 1.0]}, "feature_contri"),
        ({"missing_value_policy": "local_imputation"}, "missing_value_policy"),
    ]

    for extra, pattern in bad_cases:
        params = {
            "objective": "regression",
            "linear_tree": True,
            "linear_split_gain": True,
            "verbosity": -1,
        }
        params.update(extra)
        with pytest.raises(flc.basic.FalcataError, match=pattern):
            flc.train(params, flc.Dataset(X, label=y, params={"linear_tree": True}), num_boost_round=2)

    if CUDA_ENABLED:
        # CUDA linear_split_gain + GOSS must train cleanly and match CPU quality.
        goss_base = {
            "objective": "regression",
            "data_sample_strategy": "goss",
            "top_rate": 0.3,
            "other_rate": 0.2,
            "linear_tree": True,
            "linear_split_gain": True,
            "num_leaves": 7,
            "learning_rate": 0.2,
            "seed": 7,
            "verbosity": -1,
        }
        bst_cpu_goss = flc.train(
            {**goss_base, "device_type": "cpu"},
            flc.Dataset(X, label=y, params={"linear_tree": True, "device_type": "cpu"}),
            num_boost_round=10,
        )
        bst_cuda_goss = flc.train(
            {**goss_base, "device_type": "cuda"},
            flc.Dataset(X, label=y, params={"linear_tree": True, "device_type": "cuda"}),
            num_boost_round=10,
        )
        p_cpu_goss = bst_cpu_goss.predict(X)
        p_cuda_goss = bst_cuda_goss.predict(X)
        assert np.all(np.isfinite(p_cuda_goss))
        rmse_cpu = float(np.sqrt(np.mean((p_cpu_goss - y) ** 2)))
        rmse_cuda = float(np.sqrt(np.mean((p_cuda_goss - y) ** 2)))
        assert abs(rmse_cuda - rmse_cpu) < 0.25
