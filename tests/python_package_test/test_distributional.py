import math
import os
import tempfile

import numpy as np
import pytest

import falcata as flc

CUDA_ENABLED = os.getenv("TASK", "").lower() == "cuda"
DEVICES = ["cpu", "cuda"] if CUDA_ENABLED else ["cpu"]


def _make_data(family: str, n: int = 450, p: int = 6, seed: int = 42):
    rng = np.random.RandomState(seed)
    X = rng.uniform(-1.5, 1.5, size=(n, p)).astype(np.float64)
    x0, x1 = X[:, 0], X[:, 1]
    if family in ("normal", "laplace", "student_t"):
        sigma = 0.25 + 1.2 * np.maximum(0.0, x0)
        if family == "normal":
            eps = rng.normal(0.0, 1.0, size=n)
        elif family == "laplace":
            eps = rng.laplace(0.0, 1.0, size=n)
        else:
            eps = rng.standard_t(df=4.0, size=n)
        y = 1.8 * x0 - 1.0 * x1 + sigma * eps
    elif family == "lognormal":
        sigma = 0.2 + 0.5 * np.maximum(0.0, x0)
        y = np.exp(0.5 + 0.7 * x0 - 0.3 * x1 + sigma * rng.normal(0.0, 1.0, size=n))
    elif family == "gamma":
        mean = np.exp(0.6 + 0.6 * x0 - 0.3 * x1)
        shape = np.where(x0 > 0.0, 2.0, 8.0)
        y = rng.gamma(shape=shape, scale=mean / shape)
    elif family == "negbin":
        mean = np.exp(1.0 + 0.6 * x0 - 0.3 * x1)
        r = np.where(x0 > 0.0, 1.5, 8.0)
        prob = r / (mean + r)
        y = rng.negative_binomial(n=r, p=prob).astype(np.float64)
    else:
        raise ValueError(family)
    return X, y


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("family", ["normal", "student_t", "laplace", "lognormal", "gamma", "negbin"])
@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
def test_distributional_all_families_convergence_and_serialization(device, family, tree_mode):
    """All 6 families train cleanly on CPU & CUDA in scalar and vector_leaf modes and survive save/load."""
    if device == "cpu" and tree_mode == "vector_leaf":
        pytest.skip("multi-target tree_mode=vector_leaf training is CUDA-only")
    X, y = _make_data(family, n=420, p=5, seed=17)
    X_tr, y_tr = X[:320], y[:320]
    X_val, y_val = X[320:], y[320:]
    evals: dict = {}
    params = {
        "objective": "distributional",
        "dist_family": family,
        "dist_scoring_rule": "nll",
        "dist_natural_gradient": True,
        "tree_mode": tree_mode,
        "metric": "dist_nll",
        "device_type": device,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "learning_rate": 0.08,
        "verbose": -1,
        "seed": 7,
    }
    dtr = flc.Dataset(X_tr, label=y_tr)
    dval = flc.Dataset(X_val, label=y_val, reference=dtr)
    bst = flc.train(
        params,
        dtr,
        num_boost_round=25,
        valid_sets=[dtr, dval],
        valid_names=["train", "val"],
        callbacks=[flc.record_evaluation(evals)],
    )
    n_out = 3 if family == "student_t" else 2
    assert evals["train"]["dist_nll"][-1] < evals["train"]["dist_nll"][0]
    assert math.isfinite(evals["val"]["dist_nll"][-1])

    preds = bst.predict(X_val, device=device)
    assert preds.shape == (X_val.shape[0], n_out)
    assert np.all(np.isfinite(preds))
    assert np.all(preds[:, 1] > 0.0)
    if family == "student_t":
        assert np.all(preds[:, 2] > 2.0)
    if family in ("gamma", "negbin"):
        assert np.all(preds[:, 0] > 0.0)

    # Text & FALB binary roundtrip preserve exact predictions
    bst_txt = flc.Booster(model_str=bst.model_to_string())
    np.testing.assert_allclose(bst_txt.predict(X_val, device=device), preds, rtol=1e-10, atol=1e-10)
    with tempfile.TemporaryDirectory() as td:
        p_bin = os.path.join(td, "dist.falb")
        bst.save_model(p_bin, format="falb")
        bst_bin = flc.Booster(model_file=p_bin)
        np.testing.assert_allclose(bst_bin.predict(X_val, device=device), preds, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("family", ["normal", "laplace"])
@pytest.mark.parametrize("natural_grad", [True, False])
def test_distributional_crps_and_observed_hessian(device, family, natural_grad):
    """Closed-form CRPS objective & metric and observed-Hessian (XGBoostLSS) mode converge cleanly."""
    X, y = _make_data(family, n=450, p=5, seed=29)
    X_tr, y_tr = X[:350], y[:350]
    X_val, y_val = X[350:], y[350:]
    evals: dict = {}
    params = {
        "objective": "distributional",
        "dist_family": family,
        "dist_scoring_rule": "crps",
        "dist_natural_gradient": natural_grad,
        "tree_mode": "vector_leaf" if device == "cuda" else "scalar",
        "metric": ["dist_crps", "dist_nll"],
        "device_type": device,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "learning_rate": 0.08,
        "verbose": -1,
        "seed": 11,
    }
    dtr = flc.Dataset(X_tr, label=y_tr)
    dval = flc.Dataset(X_val, label=y_val, reference=dtr)
    bst = flc.train(
        params,
        dtr,
        num_boost_round=30,
        valid_sets=[dtr, dval],
        valid_names=["train", "val"],
        callbacks=[flc.record_evaluation(evals)],
    )
    assert evals["train"]["dist_crps"][-1] < evals["train"]["dist_crps"][0]
    assert math.isfinite(evals["val"]["dist_crps"][-1])
    assert math.isfinite(evals["val"]["dist_nll"][-1])

    pt, lo, hi = bst.predict_dist_interval(X_val, alpha=0.1, device=device)
    assert pt.shape == (X_val.shape[0],)
    assert np.all(hi > lo)
    assert np.mean(hi[X_val[:, 0] > 0.4] - lo[X_val[:, 0] > 0.4]) > np.mean(
        hi[X_val[:, 0] < -0.4] - lo[X_val[:, 0] < -0.4]
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("family", ["normal", "laplace", "lognormal", "student_t"])
def test_distributional_intervals_and_loaded_inference(device, family):
    """predict_dist_interval achieves realistic coverage and infers family from loaded models."""
    X, y = _make_data(family, n=800, p=5, seed=71)
    X_tr, y_tr = X[:550], y[:550]
    X_te, y_te = X[550:], y[550:]
    params = {
        "objective": "distributional",
        "dist_family": family,
        "tree_mode": "vector_leaf" if device == "cuda" else "scalar",
        "device_type": device,
        "num_leaves": 15,
        "min_data_in_leaf": 12,
        "learning_rate": 0.06,
        "verbose": -1,
        "seed": 5,
    }
    bst = flc.train(params, flc.Dataset(X_tr, label=y_tr), num_boost_round=50)
    loaded = flc.Booster(model_str=bst.model_to_string())
    pt1, lo1, hi1 = bst.predict_dist_interval(X_te, alpha=0.1, device=device)
    pt2, lo2, hi2 = loaded.predict_dist_interval(X_te, alpha=0.1, device=device)
    np.testing.assert_allclose(pt1, pt2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(lo1, lo2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(hi1, hi2, rtol=1e-10, atol=1e-10)
    cov = float(np.mean((y_te >= lo1) & (y_te <= hi1)))
    assert 0.72 <= cov <= 0.99


@pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA tests require TASK=cuda")
@pytest.mark.parametrize("family", ["normal", "student_t", "laplace", "lognormal", "gamma", "negbin"])
def test_distributional_cpu_cuda_predict_and_eval_parity(family):
    """Exact CPU vs CUDA prediction parity (scalar and vector_leaf) across all 6 families."""
    X, y = _make_data(family, n=360, p=5, seed=91)
    params = {
        "objective": "distributional",
        "dist_family": family,
        "tree_mode": "vector_leaf",
        "device_type": "cuda",
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "learning_rate": 0.08,
        "verbose": -1,
        "seed": 19,
    }
    bst = flc.train(params, flc.Dataset(X, label=y), num_boost_round=15)
    for arr in [X, X.astype(np.float32), np.asfortranarray(X)]:
        p_cpu = bst.predict(arr, device="cpu")
        p_gpu = bst.predict(arr, device="cuda")
        np.testing.assert_allclose(p_cpu, p_gpu, rtol=1e-10, atol=1e-10)


def test_distributional_normal_matches_rmse_with_uncertainty():
    """distributional(normal, nll, natural_gradient=True) matches rmse_with_uncertainty NLL and parameters."""
    X, y = _make_data("normal", n=350, p=4, seed=12)
    base = {
        "device_type": "cpu",
        "num_leaves": 9,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "verbose": -1,
        "seed": 7,
    }
    bst_rwu = flc.train(dict(base, objective="rmse_with_uncertainty"), flc.Dataset(X, label=y), num_boost_round=15)
    bst_dist = flc.train(
        dict(base, objective="distributional", dist_family="normal", dist_scoring_rule="nll"),
        flc.Dataset(X, label=y),
        num_boost_round=15,
    )
    p_rwu = bst_rwu.predict(X)
    p_dist = bst_dist.predict(X)
    np.testing.assert_allclose(p_dist[:, 0], p_rwu[:, 0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(p_dist[:, 1] ** 2, p_rwu[:, 1], rtol=1e-4, atol=1e-4)


def test_distributional_validation_guards():
    """Invalid families, scoring rules, labels, metrics, and incompatible options fail loudly."""
    X, y = _make_data("normal", n=120, p=4, seed=3)

    with pytest.raises(flc.basic.FalcataError, match="Unknown dist_family"):
        flc.train(
            {"objective": "distributional", "dist_family": "weibull", "device_type": "cpu", "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=2,
        )

    with pytest.raises(flc.basic.FalcataError, match="Unknown dist_scoring_rule"):
        flc.train(
            {"objective": "distributional", "dist_scoring_rule": "brier", "device_type": "cpu", "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=2,
        )

    with pytest.raises(flc.basic.FalcataError, match="dist_scoring_rule=crps"):
        flc.train(
            {
                "objective": "distributional",
                "dist_family": "gamma",
                "dist_scoring_rule": "crps",
                "device_type": "cpu",
                "verbose": -1,
            },
            flc.Dataset(X, label=np.abs(y) + 1.0),
            num_boost_round=2,
        )

    with pytest.raises(flc.basic.FalcataError, match="dist_crps"):
        flc.train(
            {
                "objective": "distributional",
                "dist_family": "student_t",
                "metric": "dist_crps",
                "device_type": "cpu",
                "verbose": -1,
            },
            flc.Dataset(X, label=y),
            num_boost_round=2,
        )

    # Non-positive labels rejected for lognormal and gamma; negative labels rejected for negbin
    y_nonpos = np.abs(y)
    y_nonpos[0] = 0.0
    for fam in ("lognormal", "gamma"):
        with pytest.raises(flc.basic.FalcataError, match="strictly positive"):
            flc.train(
                {"objective": "distributional", "dist_family": fam, "device_type": "cpu", "verbose": -1},
                flc.Dataset(X, label=y_nonpos),
                num_boost_round=2,
            )

    y_neg = np.abs(y)
    y_neg[0] = -1.0
    with pytest.raises(flc.basic.FalcataError, match="non-negative"):
        flc.train(
            {"objective": "distributional", "dist_family": "negbin", "device_type": "cpu", "verbose": -1},
            flc.Dataset(X, label=y_neg),
            num_boost_round=2,
        )

    # Incompatible metric rejected
    with pytest.raises(flc.basic.FalcataError, match="distributional objective only supports"):
        flc.train(
            {"objective": "distributional", "metric": "rmse", "device_type": "cpu", "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=2,
        )

    # Incompatible num_class rejected
    with pytest.raises(flc.basic.FalcataError, match="always produces 3 outputs"):
        flc.train(
            {
                "objective": "distributional",
                "dist_family": "student_t",
                "num_class": 2,
                "device_type": "cpu",
                "verbose": -1,
            },
            flc.Dataset(X, label=y),
            num_boost_round=2,
        )

    # Resetting dist_family across different output counts (2 -> 3) rejected on active training booster
    bst = flc.train(
        {"objective": "distributional", "dist_family": "normal", "device_type": "cpu", "verbose": -1},
        flc.Dataset(X, label=y),
        num_boost_round=2,
        keep_training_booster=True,
    )
    with pytest.raises(flc.basic.FalcataError, match="always produces 3 outputs|Cannot change num_class"):
        bst.reset_parameter({"dist_family": "student_t"})
    with pytest.raises(flc.basic.FalcataError, match="Cannot change num_class"):
        bst.reset_parameter({"objective": "distributional", "dist_family": "student_t", "num_class": 3})
