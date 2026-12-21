# coding: utf-8
"""Tests for rmse_with_uncertainty objective/metric and single-pass virtual ensembles (CPU & CUDA)."""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="CUDA test requires TASK=cuda",
)


def _compute_endpoints(total_iter: int, start_iter: int, num_iter: int, k: int):
    end_iter = min(total_iter, num_iter) if num_iter > 0 else total_iter
    first_end = min(start_iter, end_iter) if start_iter > 0 else max(1, end_iter // 2)
    if end_iter - first_end + 1 < k:
        first_end = end_iter - k + 1
    span = end_iter - first_end
    return [first_end + (span * m) // (k - 1) for m in range(k)]


def _make_heteroscedastic_data(n: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2.0, 2.0, size=(n, 6)).astype(np.float32)
    mean_true = np.sin(1.5 * X[:, 0]) + 0.5 * X[:, 1]
    # Heteroscedastic noise: small for x0 < 0 (sigma=0.15), large for x0 > 0 (sigma=1.2)
    sigma_true = np.where(X[:, 0] > 0.0, 1.2, 0.15)
    y = (mean_true + rng.normal(0.0, sigma_true)).astype(np.float32)
    return X, y, mean_true, sigma_true**2


def test_rmse_with_uncertainty_heteroscedastic_cpu():
    X, y, mean_true, var_true = _make_heteroscedastic_data(n=1500, seed=7)
    X_tr, y_tr = X[:1100], y[:1100]
    X_te, y_te = X[1100:], y[1100:]
    dtrain = flc.Dataset(X_tr, label=y_tr)
    dvalid = flc.Dataset(X_te, label=y_te, reference=dtrain)

    evals = {}
    bst = flc.train(
        {
            "device_type": "cpu",
            "objective": "rmse_with_uncertainty",
            "learning_rate": 0.05,
            "num_leaves": 15,
            "min_data_in_leaf": 20,
            "verbose": -1,
            "seed": 42,
        },
        dtrain,
        num_boost_round=80,
        valid_sets=[dvalid],
        callbacks=[flc.record_evaluation(evals)],
    )
    nll_curve = evals["valid_0"]["rmse_with_uncertainty"]
    assert nll_curve[-1] < nll_curve[0] - 0.3

    preds = bst.predict(X_te)
    assert preds.shape == (len(X_te), 2)
    assert np.all(np.isfinite(preds))
    assert np.all(preds[:, 1] > 0.0)

    # Verify mean tracks signal and predicted variance separates low-noise vs high-noise regimes
    rmse_mean = float(np.sqrt(np.mean((preds[:, 0] - mean_true[1100:]) ** 2)))
    assert rmse_mean < 0.45
    low_noise = X_te[:, 0] < -0.3
    high_noise = X_te[:, 0] > 0.3
    assert np.mean(preds[high_noise, 1]) > 3.0 * np.mean(preds[low_noise, 1])

    # Verify manual NLL matches recorded metric exactly
    raw = bst.predict(X_te, raw_score=True)
    log_std = np.clip(raw[:, 1], -15.0, 15.0)
    manual_nll = float(
        np.mean(0.5 * (y_te - raw[:, 0]) ** 2 * np.exp(-2.0 * log_std) + log_std + 0.5 * np.log(2 * np.pi))
    )
    np.testing.assert_allclose(nll_curve[-1], manual_nll, rtol=1e-6, atol=1e-6)


@_REQUIRES_CUDA
@pytest.mark.parametrize("use_weights", [False, True])
def test_rmse_with_uncertainty_cuda_cpu_parity(use_weights):
    X, y, _, _ = _make_heteroscedastic_data(n=1000, seed=13)
    rng = np.random.default_rng(13)
    w = rng.uniform(0.2, 2.0, size=len(y)).astype(np.float32) if use_weights else None
    X_tr, y_tr = X[:750], y[:750]
    X_te, y_te = X[750:], y[750:]
    w_tr = w[:750] if w is not None else None
    w_te = w[750:] if w is not None else None

    base = {
        "objective": "rmse_with_uncertainty",
        "learning_rate": 0.08,
        "num_leaves": 15,
        "min_data_in_leaf": 15,
        "deterministic": True,
        "quant_mode": "none",
        "verbose": -1,
        "seed": 19,
    }
    eval_cpu, eval_gpu = {}, {}
    dtr_c = flc.Dataset(X_tr, label=y_tr, weight=w_tr)
    dva_c = flc.Dataset(X_te, label=y_te, weight=w_te, reference=dtr_c)
    bst_cpu = flc.train(
        {**base, "device_type": "cpu"},
        dtr_c,
        num_boost_round=25,
        valid_sets=[dva_c],
        callbacks=[flc.record_evaluation(eval_cpu)],
    )

    dtr_g = flc.Dataset(X_tr, label=y_tr, weight=w_tr, params={"device_type": "cuda"})
    dva_g = flc.Dataset(X_te, label=y_te, weight=w_te, reference=dtr_g)
    bst_gpu = flc.train(
        {**base, "device_type": "cuda"},
        dtr_g,
        num_boost_round=25,
        valid_sets=[dva_g],
        callbacks=[flc.record_evaluation(eval_gpu)],
    )

    np.testing.assert_allclose(
        eval_gpu["valid_0"]["rmse_with_uncertainty"],
        eval_cpu["valid_0"]["rmse_with_uncertainty"],
        rtol=1e-5,
        atol=1e-5,
    )
    p_cpu = bst_cpu.predict(X_te, device="cpu")
    p_gpu_on_gpu = bst_gpu.predict(X_te, device="cuda", deterministic=True)
    p_gpu_on_cpu = bst_gpu.predict(X_te, device="cpu")
    np.testing.assert_allclose(p_gpu_on_gpu, p_gpu_on_cpu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p_gpu_on_gpu, p_cpu, rtol=1e-4, atol=1e-4)


def test_virtual_ensemble_exact_member_parity_and_decomposition_cpu():
    X, y, _, _ = _make_heteroscedastic_data(n=800, seed=99)
    X_tr, y_tr = X[:600], y[:600]
    X_te = X[600:]

    # 1. rmse_with_uncertainty + SGLB
    dtrain = flc.Dataset(X_tr, label=y_tr)
    bst = flc.train(
        {
            "device_type": "cpu",
            "objective": "rmse_with_uncertainty",
            "langevin": True,
            "diffusion_temperature": 1e3,
            "model_shrink_rate": 0.005,
            "learning_rate": 0.06,
            "num_leaves": 15,
            "verbose": -1,
            "seed": 42,
        },
        dtrain,
        num_boost_round=40,
    )
    K = 8
    endpoints = _compute_endpoints(40, 0, -1, K)
    members = bst.predict_virtual_ensemble(X_te, virtual_ensembles_count=K, predict_type="virt_ensembles", device="cpu")
    assert members.shape == (len(X_te), K, 2)
    for m, end_it in enumerate(endpoints):
        ref = bst.predict(X_te, num_iteration=end_it, device="cpu")
        np.testing.assert_allclose(members[:, m, :], ref, rtol=1e-12, atol=1e-12)

    uq = bst.predict_virtual_ensemble(X_te, virtual_ensembles_count=K, predict_type="total_uncertainty", device="cpu")
    assert uq.shape == (len(X_te), 3)
    np.testing.assert_allclose(uq[:, 0], np.mean(members[:, :, 0], axis=1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(uq[:, 1], np.var(members[:, :, 0], axis=1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(uq[:, 2], np.mean(members[:, :, 1], axis=1), rtol=1e-12, atol=1e-12)

    # Save & reload roundtrip (both text and .falb)
    with tempfile.TemporaryDirectory() as tmpdir:
        for ext in ("txt", "falb"):
            path = os.path.join(tmpdir, f"uq.{ext}")
            bst.save_model(path)
            loaded = flc.Booster(model_file=path)
            uq_loaded = loaded.predict_virtual_ensemble(X_te, virtual_ensembles_count=K, device="cpu")
            np.testing.assert_allclose(uq_loaded, uq, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass", "multi_regression"])
def test_virtual_ensemble_all_objectives_cpu(objective):
    rng = np.random.default_rng(101)
    X = rng.normal(size=(500, 6)).astype(np.float32)
    params = {
        "device_type": "cpu",
        "objective": objective,
        "num_leaves": 15,
        "learning_rate": 0.08,
        "verbose": -1,
        "seed": 7,
    }
    if objective == "regression":
        y = (X[:, 0] - 0.5 * X[:, 1] + rng.normal(0, 0.3, size=500)).astype(np.float32)
    elif objective == "binary":
        y = (X[:, 0] + rng.normal(0, 0.5, size=500) > 0).astype(np.float32)
    elif objective == "multiclass":
        params["num_class"] = 3
        logits = np.column_stack([X[:, 0], X[:, 1], -X[:, 0] - X[:, 1]])
        y = np.argmax(logits + rng.normal(0, 0.3, size=logits.shape), axis=1).astype(np.float32)
    else:
        params["num_class"] = 3
        y = np.column_stack([X[:, 0], X[:, 1] * 2, X[:, 0] - X[:, 2]]).astype(np.float32)

    dtrain = flc.Dataset(X[:400], label=y[:400])
    bst = flc.train(params, dtrain, num_boost_round=30)
    X_te = X[400:]
    K = 6
    endpoints = _compute_endpoints(30, 0, -1, K)

    members = bst.predict_virtual_ensemble(X_te, virtual_ensembles_count=K, predict_type="virt_ensembles", device="cpu")
    uq = bst.predict_virtual_ensemble(X_te, virtual_ensembles_count=K, predict_type="total_uncertainty", device="cpu")

    for m, end_it in enumerate(endpoints):
        ref = bst.predict(X_te, num_iteration=end_it, device="cpu")
        if ref.ndim == 1:
            np.testing.assert_allclose(members[:, m], ref, rtol=1e-12, atol=1e-12)
        else:
            np.testing.assert_allclose(members[:, m, :], ref, rtol=1e-12, atol=1e-12)

    if objective == "regression":
        assert uq.shape == (len(X_te), 2)
        np.testing.assert_allclose(uq[:, 0], np.mean(members, axis=1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(uq[:, 1], np.var(members, axis=1), rtol=1e-12, atol=1e-12)
    elif objective == "binary":
        assert uq.shape == (len(X_te), 3)
        assert np.all(uq[:, 1] >= 0.0)
        assert np.all(uq[:, 2] >= 0.0)
        np.testing.assert_allclose(uq[:, 0], np.mean(members, axis=1), rtol=1e-12, atol=1e-12)
    elif objective == "multiclass":
        assert uq.shape == (len(X_te), 3)
        assert np.all(uq[:, 0] >= uq[:, 2] - 1e-12)
        assert np.all(uq[:, 1] >= 0.0)
        np.testing.assert_allclose(uq[:, 0] - uq[:, 2], uq[:, 1], rtol=1e-12, atol=1e-12)
    else:
        assert uq.shape == (len(X_te), 3, 2)
        np.testing.assert_allclose(uq[:, :, 0], np.mean(members, axis=1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(uq[:, :, 1], np.var(members, axis=1), rtol=1e-12, atol=1e-12)


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    "objective", ["rmse_with_uncertainty", "regression", "binary", "multiclass", "multi_regression"]
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_virtual_ensemble_cuda_cpu_parity(objective, dtype):
    rng = np.random.default_rng(202)
    X = rng.normal(size=(600, 8)).astype(dtype)
    params = {
        "device_type": "cuda",
        "objective": objective,
        "num_leaves": 15,
        "learning_rate": 0.07,
        "verbose": -1,
        "seed": 11,
    }
    if objective in ("regression", "rmse_with_uncertainty"):
        y = (np.sin(X[:, 0]) + rng.normal(0, 0.3 + 0.5 * (X[:, 1] > 0), size=600)).astype(np.float32)
    elif objective == "binary":
        y = (X[:, 0] - X[:, 1] + rng.normal(0, 0.5, size=600) > 0).astype(np.float32)
    elif objective == "multiclass":
        params["num_class"] = 4
        logits = X[:, :4]
        y = np.argmax(logits + rng.normal(0, 0.3, size=logits.shape), axis=1).astype(np.float32)
    else:
        params["num_class"] = 3
        y = np.column_stack([X[:, 0], X[:, 1], X[:, 2]]).astype(np.float32)

    dtrain = flc.Dataset(X[:450], label=y[:450], params={"device_type": "cuda"})
    bst = flc.train(params, dtrain, num_boost_round=36)
    X_te = X[450:]

    for pt in ("virt_ensembles", "total_uncertainty"):
        ref_cpu = bst.predict_virtual_ensemble(X_te, virtual_ensembles_count=9, predict_type=pt, device="cpu")
        gpu_fast = bst.predict_virtual_ensemble(
            X_te, virtual_ensembles_count=9, predict_type=pt, device="cuda", deterministic=False
        )
        gpu_det = bst.predict_virtual_ensemble(
            X_te, virtual_ensembles_count=9, predict_type=pt, device="cuda", deterministic=True
        )
        np.testing.assert_allclose(gpu_det, ref_cpu, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(gpu_fast, ref_cpu, rtol=1e-10, atol=1e-10)


@_REQUIRES_CUDA
def test_virtual_ensemble_rf_oblivious_and_sklearn_wrapper():
    X, y, _, _ = _make_heteroscedastic_data(n=700, seed=55)
    X_tr, y_tr = X[:500], y[:500]
    X_te = X[500:]

    # 1. RF with average_output=True: verify each prefix divides by its own endpoint e_m
    dtr = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda"})
    rf = flc.train(
        {
            "device_type": "cuda",
            "boosting": "rf",
            "objective": "regression",
            "bagging_fraction": 0.7,
            "bagging_freq": 1,
            "num_leaves": 15,
            "verbose": -1,
            "seed": 3,
        },
        dtr,
        num_boost_round=24,
    )
    endpoints = _compute_endpoints(24, 0, -1, 6)
    m_gpu = rf.predict_virtual_ensemble(X_te, virtual_ensembles_count=6, predict_type="virt_ensembles", device="cuda")
    m_cpu = rf.predict_virtual_ensemble(X_te, virtual_ensembles_count=6, predict_type="virt_ensembles", device="cpu")
    np.testing.assert_allclose(m_gpu, m_cpu, rtol=1e-10, atol=1e-10)
    for m, end_it in enumerate(endpoints):
        np.testing.assert_allclose(
            m_gpu[:, m], rf.predict(X_te, num_iteration=end_it, device="cpu"), rtol=1e-10, atol=1e-10
        )

    # 2. Oblivious + quantized + SGLB + rmse_with_uncertainty + sklearn FalcataRegressor
    reg = flc.FalcataRegressor(
        objective="rmse_with_uncertainty",
        device_type="cuda",
        tree_growth="oblivious",
        max_depth=5,
        langevin=True,
        diffusion_temperature=1e4,
        model_shrink_rate=0.002,
        n_estimators=40,
        learning_rate=0.06,
        random_state=42,
        verbose=-1,
    )
    reg.fit(X_tr, y_tr)
    uq_gpu = reg.predict_virtual_ensemble(X_te, virtual_ensembles_count=8, device="cuda")
    uq_cpu = reg.predict_virtual_ensemble(X_te, virtual_ensembles_count=8, device="cpu")
    assert uq_gpu.shape == (len(X_te), 3)
    np.testing.assert_allclose(uq_gpu, uq_cpu, rtol=1e-10, atol=1e-10)


def test_virtual_ensemble_edge_cases_and_validation():
    rng = np.random.default_rng(7)
    X = pd.DataFrame({f"f{i}": rng.normal(size=120).astype(np.float32) for i in range(4)})
    y = rng.normal(size=120).astype(np.float32)
    bst = flc.train(
        {"device_type": "cpu", "objective": "regression", "num_leaves": 7, "verbose": -1},
        flc.Dataset(X, label=y),
        num_boost_round=10,
    )

    # pandas DataFrame input + 0-row input
    uq_df = bst.predict_virtual_ensemble(X[:10], virtual_ensembles_count=5, device="cpu")
    assert uq_df.shape == (10, 2)
    uq_empty = bst.predict_virtual_ensemble(X[:0], virtual_ensembles_count=5, device="cpu")
    assert uq_empty.shape == (0, 2)

    # Invalid arguments
    with pytest.raises(ValueError, match="virtual_ensembles_count"):
        bst.predict_virtual_ensemble(X[:5], virtual_ensembles_count=1)
    with pytest.raises(ValueError, match="predict_type"):
        bst.predict_virtual_ensemble(X[:5], predict_type="bogus")
    with pytest.raises(flc.basic.FalcataError, match="cannot exceed"):
        bst.predict_virtual_ensemble(X[:5], virtual_ensembles_count=20)
    with pytest.raises(flc.basic.FalcataError, match="always produces 2 outputs"):
        flc.train(
            {"device_type": "cpu", "objective": "rmse_with_uncertainty", "num_class": 3},
            flc.Dataset(X, label=y),
            num_boost_round=2,
        )
    with pytest.raises(flc.basic.FalcataError, match="only supports rmse_with_uncertainty"):
        flc.train(
            {"device_type": "cpu", "objective": "rmse_with_uncertainty", "metric": "rmse"},
            flc.Dataset(X, label=y),
            num_boost_round=2,
        )

    # Custom 2-output objective paired with rmse_with_uncertainty metric must be accepted
    def dummy_fobj(preds, train_data):
        n = len(train_data.get_label())
        return np.zeros(2 * n, dtype=np.float32), np.ones(2 * n, dtype=np.float32)

    evals_custom = {}
    d_cust = flc.Dataset(X, label=y)
    flc.train(
        {
            "device_type": "cpu",
            "objective": dummy_fobj,
            "num_class": 2,
            "metric": "rmse_with_uncertainty",
            "verbose": -1,
        },
        d_cust,
        num_boost_round=2,
        valid_sets=[d_cust],
        callbacks=[flc.record_evaluation(evals_custom)],
    )
    assert np.all(np.isfinite(evals_custom["training"]["rmse_with_uncertainty"]))

    # Zero-weight validation set must return NaN (not 0.0)
    evals_zw = {}
    d_tr = flc.Dataset(X, label=y)
    d_zw = flc.Dataset(X[:20], label=y[:20], weight=np.zeros(20, dtype=np.float32), reference=d_tr)
    flc.train(
        {"device_type": "cpu", "objective": "rmse_with_uncertainty", "verbose": -1},
        d_tr,
        num_boost_round=3,
        valid_sets=[d_zw],
        callbacks=[flc.record_evaluation(evals_zw)],
    )
    assert np.isnan(evals_zw["valid_0"]["rmse_with_uncertainty"][-1])

    # RF average_output with raw_score=True and total_uncertainty must be rejected
    rf_cpu = flc.train(
        {
            "device_type": "cpu",
            "boosting": "rf",
            "objective": "regression",
            "bagging_fraction": 0.7,
            "bagging_freq": 1,
            "num_leaves": 7,
            "verbose": -1,
        },
        d_tr,
        num_boost_round=8,
    )
    with pytest.raises(flc.basic.FalcataError, match="average_output"):
        rf_cpu.predict_virtual_ensemble(
            X[:5], virtual_ensembles_count=4, predict_type="total_uncertainty", raw_score=True
        )

    # Sklearn wrapper with deterministic=True and device_type set must not collide on kwargs
    reg = flc.FalcataRegressor(
        objective="rmse_with_uncertainty",
        device_type="cpu",
        deterministic=True,
        n_estimators=12,
        num_leaves=7,
        random_state=42,
        verbose=-1,
    )
    reg.fit(X, y)
    uq_skl = reg.predict_virtual_ensemble(X[:10], virtual_ensembles_count=4, device="cpu", deterministic=True)
    assert uq_skl.shape == (10, 3)
    assert np.all(np.isfinite(uq_skl))
