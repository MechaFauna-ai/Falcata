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
def test_vector_leaf_cuda_fp32_request_is_rejected():
    X, labels = _small_data()
    params = {**_base_params(), "cuda_precision": "fp32"}
    with pytest.raises(lgb.basic.FalcataError, match="requires cuda_precision=fp64"):
        lgb.train(params, lgb.Dataset(X, label=labels), num_boost_round=1)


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
