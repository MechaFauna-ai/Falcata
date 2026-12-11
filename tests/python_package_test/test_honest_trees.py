# coding: utf-8
"""Tests for Honest Trees (honest=True) on CPU, CUDA, RF, post-pruning, and Batched Ensembles."""

import numpy as np
import pytest

import falcata as flc


def _make_noisy_binary(n=3000, p=16, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    logits = (
        1.1 * X[:, 0]
        - 0.9 * X[:, 1]
        + 0.7 * X[:, 2] * X[:, 3]
        + 0.6 * np.sin(X[:, 4])
        - 0.5 * (X[:, 5] > 0.3).astype(np.float32)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=n) < probs).astype(np.float32)
    return X, y


def _make_regression(n=2500, p=12, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (1.5 * X[:, 0] - 1.2 * X[:, 1] + 0.8 * X[:, 2] * X[:, 3] + rng.normal(scale=0.6, size=n)).astype(np.float32)
    return X, y


@pytest.mark.parametrize("fixed_sep", [False, True])
@pytest.mark.parametrize("bagging_fraction", [1.0, 0.8])
def test_honest_cpu_cuda_parity_binary_and_regression(fixed_sep, bagging_fraction):
    X, y = _make_noisy_binary(n=2400, p=12, seed=11)
    X_tr, y_tr = X[:1800], y[:1800]
    X_te = X[1800:]

    base = {
        "objective": "binary",
        "honest": True,
        "honest_ratio_leaf_examples": 0.45,
        "honest_fixed_separation": fixed_sep,
        "honest_seed": 23,
        "num_leaves": 31,
        "learning_rate": 0.08,
        "min_data_in_leaf": 15,
        "lambda_l2": 1.0,
        "quant_mode": "none",
        "verbose": -1,
        "seed": 42,
    }
    if bagging_fraction < 1.0:
        base["bagging_fraction"] = bagging_fraction
        base["bagging_freq"] = 1

    m_cpu = flc.train(
        {**base, "device_type": "cpu"},
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=25,
    )
    m_gpu = flc.train(
        {**base, "device_type": "cuda"},
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=25,
    )

    p_cpu = m_cpu.predict(X_te)
    p_gpu = m_gpu.predict(X_te)
    assert np.all(np.isfinite(p_cpu))
    assert np.all(np.isfinite(p_gpu))
    corr = float(np.corrcoef(p_cpu, p_gpu)[0, 1])
    thresh = 0.99 if bagging_fraction == 1.0 else 0.96
    assert corr > thresh, f"fixed={fixed_sep} bag={bagging_fraction}: CPU/CUDA corr={corr:.5f}"

    if bagging_fraction == 1.0:
        exact_base = {**base, "num_leaves": 8, "cuda_precision": "fp64"}
        e_cpu = flc.train(
            {**exact_base, "device_type": "cpu"},
            flc.Dataset(X_tr, label=y_tr),
            num_boost_round=5,
        )
        e_gpu = flc.train(
            {**exact_base, "device_type": "cuda"},
            flc.Dataset(X_tr, label=y_tr),
            num_boost_round=5,
        )
        np.testing.assert_allclose(e_cpu.predict(X_te), e_gpu.predict(X_te), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_honest_differs_from_greedy_and_reduces_leaf_overfitting(device):
    X, y = _make_noisy_binary(n=3200, p=16, seed=99)
    X_tr, y_tr = X[:1600], y[:1600]
    X_te, y_te = X[1600:], y[1600:]
    dtrain = flc.Dataset(X_tr, label=y_tr, params={"device_type": device, "min_data_in_leaf": 10}).construct()

    common = {
        "objective": "binary",
        "device_type": device,
        "num_leaves": 63,
        "learning_rate": 0.08,
        "min_data_in_leaf": 10,
        "lambda_l2": 0.1,
        "verbose": -1,
        "seed": 42,
    }
    m_greedy = flc.train({**common, "honest": False}, dtrain, num_boost_round=60)
    m_honest = flc.train(
        {
            **common,
            "honest": True,
            "honest_ratio_leaf_examples": 0.5,
            "honest_seed": 23,
        },
        dtrain,
        num_boost_round=60,
    )

    p_g = np.clip(m_greedy.predict(X_te), 1e-7, 1.0 - 1e-7)
    p_h = np.clip(m_honest.predict(X_te), 1e-7, 1.0 - 1e-7)
    ll_g = float(-np.mean(y_te * np.log(p_g) + (1.0 - y_te) * np.log(1.0 - p_g)))
    ll_h = float(-np.mean(y_te * np.log(p_h) + (1.0 - y_te) * np.log(1.0 - p_h)))
    brier_g = float(np.mean((p_g - y_te) ** 2))
    brier_h = float(np.mean((p_h - y_te) ** 2))

    # Honest trees prevent overconfident leaf probabilities on noisy deep trees.
    assert ll_h < ll_g, f"{device}: honest logloss {ll_h:.4f} did not beat greedy {ll_g:.4f}"
    assert brier_h < brier_g, f"{device}: honest Brier {brier_h:.4f} did not beat greedy {brier_g:.4f}"
    assert float(np.corrcoef(p_g, p_h)[0, 1]) < 0.98


def test_honest_with_categorical_post_prune_and_rf():
    rng = np.random.default_rng(123)
    n = 2000
    X = rng.normal(size=(n, 6)).astype(np.float32)
    cat = rng.integers(0, 8, size=n).astype(np.float32)
    X[:, 0] = cat
    y = (0.7 * (cat >= 4) + 0.9 * X[:, 1] - 0.6 * X[:, 2] + rng.normal(scale=0.5, size=n) > 0.3).astype(np.float32)

    for dev in ["cpu", "cuda"]:
        dtrain = flc.Dataset(
            X,
            label=y,
            categorical_feature=[0],
            params={"device_type": dev, "min_data_in_leaf": 10},
        ).construct()
        m_gbdt = flc.train(
            {
                "objective": "binary",
                "device_type": dev,
                "honest": True,
                "honest_ratio_leaf_examples": 0.4,
                "post_prune_gamma": 0.5,
                "path_smooth": 5.0,
                "num_leaves": 31,
                "learning_rate": 0.1,
                "verbose": -1,
            },
            dtrain,
            num_boost_round=15,
        )
        p = m_gbdt.predict(X)
        assert np.all(np.isfinite(p))
        assert float(np.mean((p >= 0.5) == y)) > 0.72

        m_rf = flc.train(
            {
                "objective": "binary",
                "boosting_type": "rf",
                "device_type": dev,
                "honest": True,
                "honest_ratio_leaf_examples": 0.5,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "feature_fraction": 0.8,
                "num_leaves": 31,
                "verbose": -1,
            },
            dtrain,
            num_boost_round=15,
        )
        p_rf = m_rf.predict(X)
        assert np.all(np.isfinite(p_rf))
        assert float(np.mean((p_rf >= 0.5) == y)) > 0.70


def test_honest_in_heterogeneous_batched_ensemble_and_standalone_parity():
    X, y = _make_regression(n=2400, p=10, seed=55)
    X_tr, y_tr = X[:1800], y[:1800]
    X_te, y_te = X[1800:], y[1800:]
    dtrain = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "min_data_in_leaf": 15}).construct()

    base = {
        "objective": "regression",
        "device_type": "cuda",
        "num_leaves": 31,
        "learning_rate": 0.08,
        "min_data_in_leaf": 15,
        "lambda_l2": 1.0,
        "quant_mode": "fixedpoint",
        "verbose": -1,
    }
    ens = flc.Ensemble(
        params=base,
        members=flc.Bags(k=4, rows=flc.Subsample(0.85), base_seed=31),
        overrides={
            "honest": [False, True, False, True],
            "honest_seed": [23, 23, 29, 29],
        },
    )
    ens.fit(dtrain, num_boost_round=35)
    assert len(ens.boosters_) == 4

    p0 = ens.boosters_[0].predict(X_te)
    p1 = ens.boosters_[1].predict(X_te)
    p_ens = ens.predict(X_te)
    assert np.all(np.isfinite(p_ens))
    assert float(np.corrcoef(p0, p1)[0, 1]) < 0.99
    rmse_ens = float(np.sqrt(np.mean((p_ens - y_te) ** 2)))
    rmse_0 = float(np.sqrt(np.mean((p0 - y_te) ** 2)))
    assert rmse_ens <= rmse_0 + 0.05


def test_honest_validation_errors():
    X, y = _make_regression(n=200, p=6, seed=1)
    with pytest.raises(flc.basic.FalcataError, match="honest_ratio_leaf_examples"):
        flc.train(
            {"honest": True, "honest_ratio_leaf_examples": 0.0, "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    with pytest.raises(flc.basic.FalcataError, match="honest_ratio_leaf_examples"):
        flc.train(
            {"honest": True, "honest_ratio_leaf_examples": 1.0, "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    with pytest.raises(flc.basic.FalcataError, match="linear_tree"):
        flc.train(
            {"honest": True, "linear_tree": True, "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    with pytest.raises(flc.basic.FalcataError, match="monotone_constraints"):
        flc.train(
            {"honest": True, "monotone_constraints": [1, 0, 0, 0, 0, 0], "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )


def test_honest_path_smooth_cpu_cuda_parity_and_count_formula():
    rng = np.random.default_rng(77)
    n = 1200
    X = rng.normal(size=(n, 6)).astype(np.float32)
    logits = 1.5 * X[:, 0] - 1.2 * X[:, 1]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < probs).astype(np.float32)

    common = {
        "objective": "binary",
        "honest": True,
        "honest_ratio_leaf_examples": 0.4,
        "honest_seed": 19,
        "num_leaves": 4,
        "min_data_in_leaf": 15,
        "lambda_l2": 2.0,
        "max_delta_step": 0.7,
        "path_smooth": 15.0,
        "learning_rate": 0.1,
        "quant_mode": "none",
        "verbose": -1,
    }
    b_cpu = flc.train({**common, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=6)
    b_gpu = flc.train(
        {**common, "device_type": "cuda"},
        flc.Dataset(X, label=y),
        num_boost_round=6,
    )
    np.testing.assert_allclose(b_gpu.predict(X), b_cpu.predict(X), rtol=1e-6, atol=1e-6)
    # Also verify path_smooth meaningfully blends toward parent output (differs from path_smooth=0).
    b_unsmoothed = flc.train(
        {**common, "device_type": "cpu", "path_smooth": 0.0}, flc.Dataset(X, label=y), num_boost_round=6
    )
    assert not np.allclose(b_cpu.predict(X), b_unsmoothed.predict(X))


def test_honest_cuda_regression_l1_renews_from_estimation_partition():
    rng = np.random.default_rng(202)
    n = 1500
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(scale=0.5, size=n)).astype(np.float32)

    common = {
        "objective": "regression_l1",
        "honest": True,
        "honest_ratio_leaf_examples": 0.5,
        "honest_seed": 31,
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "learning_rate": 0.15,
        "quant_mode": "none",
        "verbose": -1,
    }
    b_cpu = flc.train({**common, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=6)
    b_gpu = flc.train(
        {**common, "device_type": "cuda", "gpu_use_dp": True},
        flc.Dataset(X, label=y),
        num_boost_round=6,
    )
    # Exact parity proves CUDA RenewTreeOutput uses the estimation partition (matching CPU)
    # rather than overwriting honest leaves with structure-partition medians.
    np.testing.assert_allclose(b_gpu.predict(X), b_cpu.predict(X), rtol=1e-5, atol=1e-5)
