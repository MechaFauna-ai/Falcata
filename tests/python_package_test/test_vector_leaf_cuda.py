# coding: utf-8
"""Python-side API contract checks for CUDA vector-leaf multi-target training.

The engine parity, quantization, missing-value, tie-breaking, and prediction bit-identity sweeps live in
tests/cpp_tests/test_vector_leaf_cuda.cpp. These small tests keep the Python wrapper shapes, serialization
round-trips, eval callback, and FalcataError messages pinned.
"""

import os
import tempfile

import numpy as np
import pytest

import falcata as lgb

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _base_params():
    return {
        "device_type": "cuda",
        "quant_mode": "none",
        "objective": "multi_regression",
        "metric": "multi_rmse",
        "num_class": 2,
        "tree_mode": "vector_leaf",
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "seed": 7,
        "verbosity": -1,
        "cuda_plan": "auto,nonquant_deterministic:on",
    }


def _small_data():
    rng = np.random.default_rng(20260827)
    X = rng.normal(size=(240, 8))
    y0 = 2.0 * X[:, 0] - 1.5 * X[:, 3] + 0.05 * rng.normal(size=240)
    y1 = -1.0 * X[:, 0] + 0.5 * X[:, 7] + 0.05 * rng.normal(size=240)
    return X, np.column_stack((y0, y1))


@_REQUIRES_CUDA
def test_vector_leaf_cuda_python_api_smoke():
    X, labels = _small_data()
    train_set = lgb.Dataset(X[:160], label=labels[:160])
    valid_set = train_set.create_valid(X[160:], label=labels[160:])
    evals = {}
    booster = lgb.train(
        _base_params(),
        train_set,
        num_boost_round=4,
        valid_sets=[valid_set],
        valid_names=["valid"],
        callbacks=[lgb.record_evaluation(evals)],
    )
    assert len(evals["valid"]["multi_rmse"]) == 4
    assert evals["valid"]["multi_rmse"][-1] < evals["valid"]["multi_rmse"][0]
    prediction = booster.predict(X)
    assert prediction.shape == (240, 2)
    assert np.all(np.isfinite(prediction))

    model_text = booster.model_to_string()
    assert model_text.count("leaf_value_dim=2") == booster.num_trees()
    assert "num_tree_per_iteration=1" in model_text
    np.testing.assert_array_equal(lgb.Booster(model_str=model_text).predict(X), prediction)
    blob = booster.model_to_binary()
    np.testing.assert_array_equal(lgb.Booster(model_str=model_text).model_from_binary(blob).predict(X), prediction)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "vector_leaf.txt")
        booster.save_model(path)
        np.testing.assert_array_equal(lgb.Booster(model_file=path).predict(X), prediction)

    # Error messages surfaced through Python FalcataError.
    with pytest.raises(lgb.basic.FalcataError, match=r"tree_mode=vector_leaf.*data_sample_strategy=goss"):
        lgb.train(
            {**_base_params(), "data_sample_strategy": "goss"},
            lgb.Dataset(X, label=labels),
            num_boost_round=1,
        )
    with pytest.raises(lgb.basic.FalcataError, match="bagging"):
        lgb.train(
            {**_base_params(), "bagging_fraction": 0.5, "bagging_freq": 1, "bagging_by_query": True},
            lgb.Dataset(X, label=labels),
            num_boost_round=1,
        )
    X_cat = X.copy()
    X_cat[:, 7] = np.random.default_rng(0).integers(0, 4, size=240)
    cat_booster = lgb.train(
        {**_base_params(), "quant_mode": "fixedpoint", "num_grad_quant_bins": 16},
        lgb.Dataset(X_cat, label=labels, categorical_feature=[7]),
        num_boost_round=2,
    )
    cat_pred = cat_booster.predict(X_cat)
    assert cat_pred.shape == (240, 2)
    assert np.all(np.isfinite(cat_pred))


@_REQUIRES_CUDA
def test_vector_leaf_cuda_explicit_cpu_cuda_parity_and_quantized_roundtrip():
    rng = np.random.default_rng(20261227)
    X = rng.normal(size=(240, 8))
    base = 2.0 * X[:, 0] - 1.5 * X[:, 3] + np.where(X[:, 5] > 0.25, 1.0, -1.0)
    labels4 = np.column_stack([base + 0.4 * X[:, (t + 1) % 8] + 0.05 * rng.normal(size=240) for t in range(4)])
    booster4 = lgb.train(
        {**_base_params(), "num_class": 4},
        lgb.Dataset(X, label=labels4),
        num_boost_round=6,
    )
    cpu_pred = np.ascontiguousarray(booster4.predict(X, device="cpu"))
    assert cpu_pred.shape == (240, 4)
    for det in (False, True):
        gpu_pred = np.ascontiguousarray(booster4.predict(X, device="cuda", deterministic=det))
        assert gpu_pred.shape == cpu_pred.shape
        assert gpu_pred.dtype == cpu_pred.dtype
        np.testing.assert_array_equal(gpu_pred, cpu_pred)

    for num_targets, qbins, hbits in [(2, 16, 16), (4, 16, 16), (4, 64, 32)]:
        qlabels = labels4[:, :num_targets]
        qparams = {
            **_base_params(),
            "num_class": num_targets,
            "quant_mode": "fixedpoint",
            "num_grad_quant_bins": qbins,
            "quant_hess_bits": hbits,
            "cuda_plan": "auto",
        }
        qbooster = lgb.train(qparams, lgb.Dataset(X, label=qlabels), num_boost_round=6)
        qpred = qbooster.predict(X)
        assert qpred.shape == (240, num_targets)
        assert np.all(np.isfinite(qpred))
        qtext = qbooster.model_to_string()
        assert qtext.count(f"leaf_value_dim={num_targets}") == qbooster.num_trees()
        np.testing.assert_array_equal(lgb.Booster(model_str=qtext).predict(X), qpred)
        qblob = qbooster.model_to_binary()
        np.testing.assert_array_equal(lgb.Booster(model_str=qtext).model_from_binary(qblob).predict(X), qpred)
        with tempfile.TemporaryDirectory() as tmpdir:
            qpath = os.path.join(tmpdir, f"vector_leaf_quant_t{num_targets}_b{qbins}.txt")
            qbooster.save_model(qpath)
            np.testing.assert_array_equal(lgb.Booster(model_file=qpath).predict(X), qpred)


@_REQUIRES_CUDA
@pytest.mark.parametrize("cuda_precision", ["fp64", "fp32"])
@pytest.mark.parametrize("max_depth", [-1, 4])
@pytest.mark.parametrize("max_bin", [15, 255])
def test_vector_leaf_cuda_batched_multiplane_parity_and_determinism(cuda_precision, max_depth, max_bin):
    """Batched multi-plane non-quantized vector-leaf histograms (fixed-point FP64 and FP32)
    must match the classic per-split CUDA path and CPU reference across selective growth
    (no max_depth), depth-limited growth, 4-bit packed bins, and feature subsampling."""
    rng = np.random.default_rng(1286 + max_bin + (0 if max_depth < 0 else max_depth))
    n, d, num_targets = 1500, 16, 12
    X = (
        rng.integers(0, max_bin, size=(n, d)).astype(np.float32)
        if max_bin <= 15
        else rng.normal(size=(n, d)).astype(np.float32)
    )
    latent = 0.6 * X[:, 0] - 0.5 * X[:, 1] + 0.4 * X[:, 2]
    Y = np.column_stack(
        [(latent + rng.normal(scale=0.8, size=n) > (k - 5.5) * 0.25).astype(np.float32) for k in range(num_targets)]
    )

    base = {
        "objective": "multi_label",
        "num_class": num_targets,
        "tree_mode": "vector_leaf",
        "learning_rate": 0.08,
        "num_leaves": 15,
        "max_depth": max_depth,
        "min_data_in_leaf": 20,
        "lambda_l2": 5.0,
        "feature_fraction": 0.75,
        "feature_fraction_seed": 7,
        "max_bin": max_bin,
        "verbose": -1,
        "num_threads": 4,
        "seed": 42,
    }
    ds_params = {"max_bin": max_bin, "verbose": -1}

    p_gpu = {**base, "device_type": "cuda", "cuda_precision": cuda_precision}
    if cuda_precision == "fp64":
        p_gpu["cuda_plan"] = "auto,nonquant_deterministic:on"
    b_batched_1 = lgb.train(p_gpu, lgb.Dataset(X, label=Y, params=ds_params), num_boost_round=8)
    pred_batched_1 = b_batched_1.predict(X)
    assert pred_batched_1.shape == (n, num_targets)
    assert np.all(np.isfinite(pred_batched_1))

    if cuda_precision == "fp64":
        b_batched_2 = lgb.train(p_gpu, lgb.Dataset(X, label=Y, params=ds_params), num_boost_round=8)
        np.testing.assert_array_equal(pred_batched_1, b_batched_2.predict(X))

    b_classic = lgb.train(
        {**p_gpu, "cuda_plan": "auto,hybrid:off"},
        lgb.Dataset(X, label=Y, params=ds_params),
        num_boost_round=8,
    )
    pred_classic = b_classic.predict(X)
    tol = 1e-4 if cuda_precision == "fp32" else 1e-7
    np.testing.assert_allclose(pred_batched_1, pred_classic, rtol=tol, atol=tol)

    b_cpu = lgb.train({**base, "device_type": "cpu"}, lgb.Dataset(X, label=Y, params=ds_params), num_boost_round=8)
    pred_cpu = b_cpu.predict(X)
    cpu_tol = 1e-3 if cuda_precision == "fp32" else 1e-5
    np.testing.assert_allclose(pred_batched_1, pred_cpu, rtol=cpu_tol, atol=cpu_tol)


@_REQUIRES_CUDA
def test_vector_leaf_cuda_fp32_restore_mfb0_tail_and_bagging_outlier():
    """Regression coverage for FP32 restore_mfb0 257-bin NaN tail read and
    fixed-point scale immunity to out-of-bag outlier gradients."""
    # 1. 257-bin feature (255 non-zero bins + frequent zero MFB0 + NaN bin) under fp32.
    rng = np.random.default_rng(128601)
    n, num_targets = 2000, 4
    X = np.zeros((n, 4), dtype=np.float32)
    # Give feature 0 a frequent 0 (MFB0), 255 distinct positive values, and NaNs.
    X[:700, 0] = 0.0
    X[700:1900, 0] = np.repeat(np.linspace(1.0, 255.0, 255, dtype=np.float32), 5)[:1200]
    X[1900:, 0] = np.nan
    X[:, 1:] = rng.normal(size=(n, 3)).astype(np.float32)
    Y = np.column_stack(
        [
            np.where(np.isnan(X[:, 0]), -1.0, 0.01 * X[:, 0]) * (k + 1) + rng.normal(scale=0.1, size=n)
            for k in range(num_targets)
        ]
    ).astype(np.float32)
    params_fp32 = {
        "device_type": "cuda",
        "cuda_precision": "fp32",
        "objective": "multi_regression",
        "num_class": num_targets,
        "tree_mode": "vector_leaf",
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "max_bin": 255,
        "learning_rate": 0.1,
        "verbose": -1,
        "num_threads": 4,
        "seed": 42,
    }
    b_fp32 = lgb.train(params_fp32, lgb.Dataset(X, label=Y, params={"max_bin": 255, "verbose": -1}), num_boost_round=5)
    b_cpu = lgb.train(
        {**params_fp32, "device_type": "cpu"},
        lgb.Dataset(X, label=Y, params={"max_bin": 255, "verbose": -1}),
        num_boost_round=5,
    )
    np.testing.assert_allclose(b_fp32.predict(X), b_cpu.predict(X), rtol=5e-3, atol=5e-3)

    # 2. Bagging with extreme out-of-bag outlier label: fixed-point scale must only use in-bag rows.
    rng2 = np.random.default_rng(128602)
    X2 = rng2.normal(size=(1000, 6)).astype(np.float32)
    Y2 = np.column_stack([X2[:, 0] + 0.2 * k for k in range(4)]).astype(np.float32)
    Y2[0, 1] = 1e14
    params_bag = {
        "device_type": "cuda",
        "objective": "multi_regression",
        "num_class": 4,
        "tree_mode": "vector_leaf",
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "bagging_fraction": 0.5,
        "bagging_freq": 1,
        "bagging_seed": 7,
        "learning_rate": 0.1,
        "verbose": -1,
        "num_threads": 4,
        "seed": 7,
    }
    b_bag_batched = lgb.train(params_bag, lgb.Dataset(X2, label=Y2), num_boost_round=5)
    b_bag_classic = lgb.train(
        {**params_bag, "cuda_plan": "auto,hybrid:off"}, lgb.Dataset(X2, label=Y2), num_boost_round=5
    )
    np.testing.assert_allclose(b_bag_batched.predict(X2), b_bag_classic.predict(X2), rtol=1e-5, atol=1e-5)
