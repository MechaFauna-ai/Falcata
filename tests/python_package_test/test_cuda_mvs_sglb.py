# coding: utf-8
"""Parity, correctness, and error-guard tests for CPU/CUDA MVS and SGLB (#914)."""

import os

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK") != "cuda",
    reason="CUDA tests require TASK=cuda",
)


@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("mvs_reg", [-1.0, 0.0, 1.0])
def test_mvs_cpu_cuda_parity(objective, mvs_reg):
    rng = np.random.default_rng(123)
    n, p = 2000, 12
    X = rng.normal(size=(n, p)).astype(np.float32)
    signal = 1.5 * X[:, 0] - 1.2 * X[:, 1] + 0.8 * X[:, 2] * X[:, 3]
    if objective == "regression":
        y = (signal + rng.normal(0, 0.5, size=n)).astype(np.float32)
        extra = {}
    elif objective == "binary":
        prob = 1.0 / (1.0 + np.exp(-signal))
        y = (rng.random(n) < prob).astype(np.float32)
        extra = {}
    else:
        logits = np.column_stack([signal, -signal, 0.5 * X[:, 4] - 0.5 * X[:, 5]])
        y = np.argmax(logits + rng.normal(0, 0.4, size=logits.shape), axis=1).astype(np.float32)
        extra = {"num_class": 3}

    common = {
        "objective": objective,
        "data_sample_strategy": "mvs",
        "bagging_fraction": 0.5,
        "bagging_seed": 7,
        "mvs_reg": mvs_reg,
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "learning_rate": 0.1,
        "lambda_l2": 1.0,
        "seed": 42,
        "verbose": -1,
        **extra,
    }
    ds_cpu = flc.Dataset(X, y, params={"device_type": "cpu", "verbose": -1})
    ds_gpu = flc.Dataset(X, y, params={"device_type": "cuda", "verbose": -1})
    m_cpu = flc.train({**common, "device_type": "cpu"}, ds_cpu, num_boost_round=25)
    m_gpu = flc.train({**common, "device_type": "cuda", "quant_mode": "none"}, ds_gpu, num_boost_round=25)
    m_stoch = flc.train({**common, "device_type": "cuda", "quant_mode": "stochastic"}, ds_gpu, num_boost_round=25)
    m_fixed = flc.train({**common, "device_type": "cuda", "quant_mode": "fixedpoint"}, ds_gpu, num_boost_round=25)

    p_cpu = m_cpu.predict(X)
    p_gpu = m_gpu.predict(X)
    p_stoch = m_stoch.predict(X)
    p_fixed = m_fixed.predict(X)

    assert np.all(np.isfinite(p_gpu))
    assert np.all(np.isfinite(p_stoch))
    assert np.all(np.isfinite(p_fixed))
    # Identical 1024-bin threshold + Philox4x32-10 draws give near-exact CPU/CUDA parity.
    max_diff = float(np.max(np.abs(p_cpu - p_gpu)))
    mean_diff = float(np.mean(np.abs(p_cpu - p_gpu)))
    if objective == "multiclass":
        # FP32 vs FP64 softmax gradients can flip a boundary row's MVS draw across 75 trees;
        # verify tight log-loss and probability parity.
        yi = y.astype(int)
        ll_cpu = float(-np.mean(np.log(np.clip(p_cpu[np.arange(n), yi], 1e-12, 1.0))))
        ll_gpu = float(-np.mean(np.log(np.clip(p_gpu[np.arange(n), yi], 1e-12, 1.0))))
        ll_stoch = float(-np.mean(np.log(np.clip(p_stoch[np.arange(n), yi], 1e-12, 1.0))))
        assert abs(ll_cpu - ll_gpu) < 0.02, f"Multiclass MVS logloss mismatch: cpu={ll_cpu:.5f}, gpu={ll_gpu:.5f}"
        assert abs(ll_cpu - ll_stoch) < 0.05
        assert mean_diff < 0.03, f"MVS multiclass mean_diff too large: {mean_diff} (max={max_diff})"
    else:
        assert mean_diff < 5e-3, (
            f"MVS CPU/CUDA mean_diff too large for {objective} (mvs_reg={mvs_reg}): {mean_diff} (max={max_diff})"
        )
    if objective == "regression":
        assert np.sqrt(np.mean((p_stoch - y) ** 2)) < 1.2
        assert np.sqrt(np.mean((p_fixed - y) ** 2)) < 1.2


def test_mvs_custom_objective_and_weighted_regression():
    rng = np.random.default_rng(99)
    X = rng.normal(size=(1000, 8)).astype(np.float32)
    y = (2.0 * X[:, 0] - X[:, 1] + rng.normal(0, 0.3, size=1000)).astype(np.float32)
    w = rng.uniform(0.5, 2.5, size=1000).astype(np.float32)

    # Weighted built-in regression on CPU & CUDA
    params = {
        "objective": "regression",
        "data_sample_strategy": "mvs",
        "bagging_fraction": 0.4,
        "bagging_seed": 11,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "verbose": -1,
    }
    m_cpu = flc.train({**params, "device_type": "cpu"}, flc.Dataset(X, y, weight=w), num_boost_round=20)
    m_gpu = flc.train(
        {**params, "device_type": "cuda", "quant_mode": "none"}, flc.Dataset(X, y, weight=w), num_boost_round=20
    )
    assert float(np.mean(np.abs(m_cpu.predict(X) - m_gpu.predict(X)))) < 5e-3

    # Custom objective with MVS on CUDA (falls back cleanly to host gradient buffers)
    def l2_custom(preds, train_data):
        labels = train_data.get_label()
        return preds - labels, np.ones_like(preds)

    m_cust = flc.train(
        {
            "objective": l2_custom,
            "device_type": "cuda",
            "quant_mode": "none",
            "data_sample_strategy": "mvs",
            "bagging_fraction": 0.5,
            "num_leaves": 15,
            "learning_rate": 0.1,
            "verbose": -1,
        },
        flc.Dataset(X, y),
        num_boost_round=15,
    )
    preds = m_cust.predict(X)
    assert np.all(np.isfinite(preds))
    assert float(np.sqrt(np.mean((preds - y) ** 2))) < 1.2


@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("shrink_mode", ["constant", "decreasing"])
def test_sglb_langevin_and_model_shrink_cpu_cuda_parity(objective, shrink_mode):
    rng = np.random.default_rng(77)
    n, p = 1500, 10
    X = rng.normal(size=(n, p)).astype(np.float32)
    signal = 1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.5 * X[:, 2]
    if objective == "regression":
        y = (signal + rng.normal(0, 0.5, size=n)).astype(np.float32)
        extra = {}
    elif objective == "binary":
        y = (rng.random(n) < 1.0 / (1.0 + np.exp(-signal))).astype(np.float32)
        extra = {}
    else:
        logits = np.column_stack([signal, -signal, 0.7 * X[:, 3]])
        y = np.argmax(logits + rng.normal(0, 0.3, size=logits.shape), axis=1).astype(np.float32)
        extra = {"num_class": 3}

    common = {
        "objective": objective,
        "langevin": True,
        "diffusion_temperature": 500.0,
        "model_shrink_rate": 0.05,
        "model_shrink_mode": shrink_mode,
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "learning_rate": 0.1,
        "lambda_l2": 1.0,
        "seed": 19,
        "verbose": -1,
        **extra,
    }
    ds_cpu = flc.Dataset(X, y, params={"device_type": "cpu", "verbose": -1})
    ds_gpu = flc.Dataset(X, y, params={"device_type": "cuda", "verbose": -1})
    m_cpu = flc.train({**common, "device_type": "cpu"}, ds_cpu, num_boost_round=20)
    m_gpu = flc.train({**common, "device_type": "cuda", "quant_mode": "none"}, ds_gpu, num_boost_round=20)
    m_stoch = flc.train({**common, "device_type": "cuda", "quant_mode": "stochastic"}, ds_gpu, num_boost_round=20)

    p_cpu = m_cpu.predict(X)
    p_gpu = m_gpu.predict(X)
    p_stoch = m_stoch.predict(X)
    assert np.all(np.isfinite(p_gpu))
    assert np.all(np.isfinite(p_stoch))
    # Bit-identical Philox4x32-10 Box-Muller noise on CPU and CUDA!
    if objective == "multiclass":
        yi = y.astype(int)
        ll_cpu = float(-np.mean(np.log(np.clip(p_cpu[np.arange(n), yi], 1e-12, 1.0))))
        ll_gpu = float(-np.mean(np.log(np.clip(p_gpu[np.arange(n), yi], 1e-12, 1.0))))
        assert abs(ll_cpu - ll_gpu) < 2e-3
        assert float(np.mean(np.abs(p_cpu - p_gpu))) < 5e-3
    else:
        assert float(np.max(np.abs(p_cpu - p_gpu))) < 1e-4


def test_model_shrink_exact_analytical_schedule():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(400, 4)).astype(np.float32)
    X[:200, 0] = -2.0
    X[200:, 0] = 2.0
    y = np.concatenate([-np.ones(200), np.ones(200)]).astype(np.float32)

    for device in ["cpu", "cuda"]:
        # Constant mode: lr=0.5, msr=0.5 -> c = 0.75
        # Iter 0: F_0 = 0.5 * y; Iter 1: F_1 = (0.375 + 0.3125) * y = 0.6875 * y
        d = flc.Dataset(X, y, free_raw_data=False).construct()
        bst = flc.Booster(
            {
                "device_type": device,
                "quant_mode": "none",
                "objective": "regression",
                "boost_from_average": False,
                "num_leaves": 2,
                "lambda_l2": 0.0,
                "learning_rate": 0.5,
                "model_shrink_rate": 0.5,
                "model_shrink_mode": "constant",
                "verbose": -1,
            },
            d,
        )
        bst.update()
        np.testing.assert_allclose(bst.predict(X), 0.5 * y, atol=1e-5)
        bst.update()
        np.testing.assert_allclose(bst.predict(X), 0.6875 * y, atol=1e-5)
        bst.rollback_one_iter()
        np.testing.assert_allclose(bst.predict(X), 0.5 * y, atol=1e-5)

        # Decreasing mode: lr=0.5, msr=0.4 -> iter 1 uses c = 1 - 0.4 / 1 = 0.6
        # F_0 shrunk -> 0.3 * y; residual 0.7 * y -> F_1 = (0.3 + 0.35) * y = 0.65 * y
        m_dec = flc.train(
            {
                "device_type": device,
                "quant_mode": "none",
                "objective": "regression",
                "boost_from_average": False,
                "num_leaves": 2,
                "lambda_l2": 0.0,
                "learning_rate": 0.5,
                "model_shrink_rate": 0.4,
                "model_shrink_mode": "decreasing",
                "verbose": -1,
            },
            flc.Dataset(X, y),
            num_boost_round=2,
        )
        np.testing.assert_allclose(m_dec.predict(X, num_iteration=2), 0.65 * y, atol=1e-5)


def test_cuda_mvs_run_to_run_deterministic_and_early_stopping():
    """CUDA MVS fixed-order reductions must be run-to-run bit-identical with nonquant_deterministic:on."""
    rng = np.random.default_rng(808)
    X = rng.normal(size=(1200, 8)).astype(np.float32)
    y = (1.5 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(0, 0.3, size=1200)).astype(np.float32)
    params = {
        "device_type": "cuda",
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "deterministic": True,
        "objective": "regression",
        "data_sample_strategy": "mvs",
        "bagging_fraction": 0.5,
        "bagging_seed": 13,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "seed": 42,
        "verbose": -1,
    }
    m1 = flc.train(params, flc.Dataset(X, y, params={"device_type": "cuda"}), num_boost_round=15)
    m2 = flc.train(params, flc.Dataset(X, y, params={"device_type": "cuda"}), num_boost_round=15)
    np.testing.assert_array_equal(m1.predict(X), m2.predict(X))

    # CUDA early stopping with model_shrink_rate recovers exact best checkpoint!
    X_tr, y_tr = X[:800], (100.0 + y[:800]).astype(np.float32)
    X_va, y_va = X[800:], (100.0 - y[800:]).astype(np.float32)
    es_params = {
        "device_type": "cuda",
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "objective": "regression",
        "boost_from_average": True,
        "num_leaves": 7,
        "learning_rate": 0.2,
        "model_shrink_rate": 0.2,
        "verbose": -1,
    }
    m_1 = flc.train(es_params, flc.Dataset(X_tr, y_tr, params={"device_type": "cuda"}), num_boost_round=1)
    d_tr = flc.Dataset(X_tr, y_tr, params={"device_type": "cuda"})
    d_va = flc.Dataset(X_va, y_va, reference=d_tr, params={"device_type": "cuda"})
    m_es = flc.train(
        es_params,
        d_tr,
        num_boost_round=15,
        valid_sets=[d_va],
        callbacks=[flc.early_stopping(stopping_rounds=4, verbose=False)],
    )
    assert m_es.best_iteration == 1
    np.testing.assert_allclose(m_es.predict(X_va), m_1.predict(X_va), atol=1e-5)


def test_cuda_mvs_deterministic_wide_weights():
    """CUDA MVS with deterministic=True uses exact bin sums and stays bit-identical across runs."""
    rng = np.random.default_rng(12345)
    n, p = 65536, 16
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.3 * X[:, 2] + rng.normal(0, 0.5, size=n)).astype(np.float32)
    w = (10.0 ** rng.uniform(-3.0, 5.0, size=n)).astype(np.float32)
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "deterministic": True,
        "data_sample_strategy": "mvs",
        "bagging_fraction": 0.5,
        "bagging_freq": 1,
        "bagging_seed": 13,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "seed": 42,
        "verbose": -1,
    }
    models = set()
    last_bst = None
    for _ in range(5):
        dtr = flc.Dataset(X, label=y, weight=w, params={"device_type": "cuda"})
        last_bst = flc.train(params, dtr, num_boost_round=25)
        models.add(last_bst.model_to_string())
    assert len(models) == 1, f"Expected 1 distinct model across 5 runs, got {len(models)}"
    preds = last_bst.predict(X)
    assert float(np.mean((preds - y) ** 2)) < 0.5 * float(np.var(y))


def test_model_shrink_preserves_boost_from_average_intercept():
    """Verify model_shrink_rate shrinks tree deviations, not a large target mean (e.g., YearPredictionMSD ~2000)."""
    rng = np.random.default_rng(2026)
    X = rng.normal(size=(1000, 6)).astype(np.float32)
    y = (2000.0 + 3.0 * X[:, 0] - 2.0 * X[:, 1] + rng.normal(0, 0.5, size=1000)).astype(np.float32)
    for device, qmode in [("cpu", "none"), ("cuda", "none"), ("cuda", "stochastic")]:
        m = flc.train(
            {
                "device_type": device,
                "quant_mode": qmode,
                "objective": "regression",
                "boost_from_average": True,
                "num_leaves": 15,
                "learning_rate": 0.1,
                "model_shrink_rate": 0.02,
                "langevin": True,
                "diffusion_temperature": 5000.0,
                "seed": 42,
                "verbose": -1,
            },
            flc.Dataset(X, y),
            num_boost_round=100,
        )
        pred = m.predict(X)
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        assert rmse < 1.0, (
            f"{device}/{qmode} SGLB with large target offset drifted: RMSE={rmse:.4f}, mean(pred)={np.mean(pred):.2f}"
        )


def test_langevin_temperature_controls_seed_diversity():
    rng = np.random.default_rng(17)
    X = rng.normal(size=(800, 6)).astype(np.float32)
    y = (X[:, 0] - 0.5 * X[:, 1] + rng.normal(0, 0.5, size=800)).astype(np.float32)
    ds = flc.Dataset(X, y, params={"device_type": "cuda", "verbose": -1}).construct()

    stds = []
    for temp in [20.0, 2000.0, 1e8]:
        preds = []
        for s in range(6):
            m = flc.train(
                {
                    "device_type": "cuda",
                    "quant_mode": "none",
                    "objective": "regression",
                    "langevin": True,
                    "diffusion_temperature": temp,
                    "num_leaves": 15,
                    "learning_rate": 0.1,
                    "seed": s + 1,
                    "verbose": -1,
                },
                ds,
                num_boost_round=15,
            )
            preds.append(m.predict(X))
        stds.append(float(np.mean(np.std(preds, axis=0))))

    assert stds[0] > stds[1] > stds[2], f"Expected decreasing seed std with higher temperature, got {stds}"


def test_mvs_and_sglb_combined_on_cuda():
    rng = np.random.default_rng(31)
    X = rng.normal(size=(1500, 10)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] ** 2 + rng.normal(0, 0.5, size=1500)).astype(np.float32)
    common = {
        "objective": "regression",
        "data_sample_strategy": "mvs",
        "bagging_fraction": 0.5,
        "bagging_seed": 3,
        "langevin": True,
        "diffusion_temperature": 1000.0,
        "model_shrink_rate": 0.02,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "seed": 42,
        "verbose": -1,
    }
    m_cpu = flc.train({**common, "device_type": "cpu"}, flc.Dataset(X, y), num_boost_round=25)
    m_gpu = flc.train({**common, "device_type": "cuda", "quant_mode": "none"}, flc.Dataset(X, y), num_boost_round=25)
    m_stoch = flc.train(
        {**common, "device_type": "cuda", "quant_mode": "stochastic"}, flc.Dataset(X, y), num_boost_round=25
    )
    assert float(np.mean(np.abs(m_cpu.predict(X) - m_gpu.predict(X)))) < 5e-3
    assert np.all(np.isfinite(m_stoch.predict(X)))


def test_mvs_and_sglb_validation_guards():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4)).astype(np.float32)
    y = rng.normal(size=200).astype(np.float32)

    # MVS invalid with RF
    with pytest.raises(flc.basic.FalcataError, match="does not support data_sample_strategy=mvs"):
        flc.train(
            {"boosting": "rf", "data_sample_strategy": "mvs", "bagging_fraction": 0.5, "verbose": -1},
            flc.Dataset(X, y),
            2,
        )

    # model_shrink_rate invalid with constant lr*msr >= 1
    with pytest.raises(flc.basic.FalcataError, match="learning_rate \\* model_shrink_rate"):
        flc.train({"learning_rate": 0.5, "model_shrink_rate": 2.0, "verbose": -1}, flc.Dataset(X, y), 2)

    # model_shrink_rate invalid with decreasing msr >= 1
    with pytest.raises(flc.basic.FalcataError, match="model_shrink_rate must be < 1.0"):
        flc.train({"model_shrink_mode": "decreasing", "model_shrink_rate": 1.0, "verbose": -1}, flc.Dataset(X, y), 2)

    # model_shrink_rate invalid with external init_score
    with pytest.raises(flc.basic.FalcataError, match="init_score"):
        flc.train(
            {"model_shrink_rate": 0.1, "verbose": -1},
            flc.Dataset(X, y, init_score=np.ones(200, dtype=np.float64)),
            3,
        )

    # langevin invalid with RF
    with pytest.raises(flc.basic.FalcataError, match="langevin=true is not supported with boosting=rf"):
        flc.train(
            {"boosting": "rf", "bagging_freq": 1, "bagging_fraction": 0.8, "langevin": True, "verbose": -1},
            flc.Dataset(X, y),
            2,
        )
