# coding: utf-8
"""Tests for automatic rare-class binary fixedpoint defaults (CPU and CUDA)."""

import os

import numpy as np
import pytest

import falcata as flc

_HAS_CUDA = os.environ.get("TASK", "") == "cuda"
_REQUIRES_CUDA = pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA-enabled Falcata build (set TASK=cuda)")


def _logloss(pred: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(pred, 1e-15, 1.0 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log1p(-p)))


def _model_trees(booster: flc.Booster) -> str:
    return booster.model_to_string().split("parameters:")[0]


def _make_rare_binary(seed: int, pos_fraction: float, n_train: int = 9600, n_test: int = 20000):
    rng = np.random.default_rng(seed)
    m = 10
    X_tr = rng.standard_normal((n_train, m)).astype(np.float32)
    X_te = rng.standard_normal((n_test, m)).astype(np.float32)
    w = rng.standard_normal(m)
    s_tr = X_tr.astype(np.float64) @ w
    s_te = X_te.astype(np.float64) @ w
    thr = float(np.quantile(s_tr, 1.0 - pos_fraction))
    y_tr = (s_tr > thr).astype(np.float32)
    y_te = (s_te > thr).astype(np.float32)
    return X_tr, y_tr, X_te, y_te


def _train_model(X, y, params, rounds=25, weight=None):
    ds = flc.Dataset(X, label=y, weight=weight, params=params).construct()
    return flc.train(params, ds, num_boost_round=rounds)


def _base_params(device: str):
    return {
        "device_type": device,
        "objective": "binary",
        "num_leaves": 127,
        "max_depth": 8,
        "min_data_in_leaf": 1,
        "learning_rate": 0.1,
        "feature_fraction": 1.0,
        "bagging_fraction": 1.0,
        "num_threads": 2,
        "seed": 42,
        "verbose": -1,
        "metric": "None",
        "cuda_plan": "auto",
    }


def _check_rare_1in100_quality(device: str):
    X_tr, y_tr, X_te, y_te = _make_rare_binary(seed=240, pos_fraction=0.01)
    base = _base_params(device)

    m_full = _train_model(X_tr, y_tr, {**base, "quant_mode": "none"})
    m_auto = _train_model(X_tr, y_tr, {**base, "quant_mode": "fixedpoint"})
    m_arm6 = _train_model(
        X_tr,
        y_tr,
        {
            **base,
            "quant_mode": "fixedpoint",
            "quant_bins": 256,
            "quant_train_renew_leaf": True,
            "cuda_plan": "auto,robust_scale:off",
        },
    )
    m_old = _train_model(
        X_tr,
        y_tr,
        {
            **base,
            "quant_mode": "fixedpoint",
            "quant_bins": 64,
            "quant_train_renew_leaf": False,
            "cuda_plan": "auto,robust_scale:on",
        },
    )

    # Auto default must be bit-identical to explicit arm 6 on 1-in-100 binary data.
    assert _model_trees(m_auto) == _model_trees(m_arm6)

    ll_full = _logloss(m_full.predict(X_te), y_te)
    ll_auto = _logloss(m_auto.predict(X_te), y_te)
    ll_old = _logloss(m_old.predict(X_te), y_te)

    assert ll_auto <= ll_full * 1.05, f"{device}: ll_auto={ll_auto:.5f} vs ll_full={ll_full:.5f}"
    # Sanity check that the fixture actually reproduces the old failure mode.
    assert ll_old > ll_full * 1.20, f"{device}: ll_old={ll_old:.5f} did not degrade vs ll_full={ll_full:.5f}"


def test_rare_binary_1in100_fixedpoint_cpu():
    _check_rare_1in100_quality("cpu")


@_REQUIRES_CUDA
def test_rare_binary_1in100_fixedpoint_cuda():
    _check_rare_1in100_quality("cuda")


def _check_threshold_and_weights(device: str):
    rng = np.random.default_rng(123)
    n, m = 1000, 8
    X = rng.standard_normal((n, m)).astype(np.float32)
    order = np.argsort(X[:, 0])
    base = {**_base_params(device), "num_leaves": 15, "max_depth": 4}

    def _run(y, weight=None):
        m_auto = _train_model(X, y, {**base, "quant_mode": "fixedpoint"}, rounds=10, weight=weight)
        m_arm6 = _train_model(
            X,
            y,
            {
                **base,
                "quant_mode": "fixedpoint",
                "quant_bins": 256,
                "quant_train_renew_leaf": True,
                "cuda_plan": "auto,robust_scale:off",
            },
            rounds=10,
            weight=weight,
        )
        m_old = _train_model(
            X,
            y,
            {
                **base,
                "quant_mode": "fixedpoint",
                "quant_bins": 64,
                "quant_train_renew_leaf": False,
                "cuda_plan": "auto,robust_scale:on",
            },
            rounds=10,
            weight=weight,
        )
        return _model_trees(m_auto), _model_trees(m_arm6), _model_trees(m_old)

    # Exact 10% positive (100 / 1000) -> triggers rare-class policy.
    y_10 = np.zeros(n, dtype=np.float32)
    y_10[order[-100:]] = 1.0
    t_auto, t_arm6, t_old = _run(y_10)
    assert t_auto == t_arm6
    assert t_auto != t_old

    # Just above 10% positive (101 / 1000) -> keeps previous default.
    y_101 = np.zeros(n, dtype=np.float32)
    y_101[order[-101:]] = 1.0
    t_auto, t_arm6, t_old = _run(y_101)
    assert t_auto == t_old
    assert t_auto != t_arm6

    # Balanced overall (500 / 1000 positive), but zero-weight rows leave 50 / 550 (<10%)
    # positive among rows with weight > 0 -> triggers rare-class policy.
    y_bal = np.zeros(n, dtype=np.float32)
    y_bal[order[-500:]] = 1.0
    w_zero = np.ones(n, dtype=np.float32)
    w_zero[order[-500:-50]] = 0.0
    t_auto, t_arm6, t_old = _run(y_bal, weight=w_zero)
    assert t_auto == t_arm6
    assert t_auto != t_old


def test_rare_binary_threshold_and_zero_weight_rows_cpu():
    _check_threshold_and_weights("cpu")


@_REQUIRES_CUDA
def test_rare_binary_threshold_and_zero_weight_rows_cuda():
    _check_threshold_and_weights("cuda")


def _check_explicit_overrides(device: str):
    X_tr, y_tr, _, _ = _make_rare_binary(seed=241, pos_fraction=0.02, n_train=2000, n_test=100)
    base = {**_base_params(device), "num_leaves": 31, "max_depth": 5}

    m_auto = _train_model(X_tr, y_tr, {**base, "quant_mode": "fixedpoint"}, rounds=10)
    t_auto = _model_trees(m_auto)

    # Explicit quant_bins=64 must win (robust_scale stays auto-off, renew_leaf stays auto-on).
    m_ov_bins = _train_model(X_tr, y_tr, {**base, "quant_mode": "fixedpoint", "quant_bins": 64}, rounds=10)
    m_ex_bins = _train_model(
        X_tr,
        y_tr,
        {
            **base,
            "quant_mode": "fixedpoint",
            "quant_bins": 64,
            "quant_train_renew_leaf": True,
            "cuda_plan": "auto,robust_scale:off",
        },
        rounds=10,
    )
    assert _model_trees(m_ov_bins) == _model_trees(m_ex_bins)
    assert _model_trees(m_ov_bins) != t_auto

    # Explicit robust_scale:on must win (quant_bins stays auto-256, renew_leaf stays auto-on).
    m_ov_rs = _train_model(
        X_tr, y_tr, {**base, "quant_mode": "fixedpoint", "cuda_plan": "auto,robust_scale:on"}, rounds=10
    )
    m_ex_rs = _train_model(
        X_tr,
        y_tr,
        {
            **base,
            "quant_mode": "fixedpoint",
            "quant_bins": 256,
            "quant_train_renew_leaf": True,
            "cuda_plan": "auto,robust_scale:on",
        },
        rounds=10,
    )
    assert _model_trees(m_ov_rs) == _model_trees(m_ex_rs)

    # Explicit quant_train_renew_leaf=False must win (quant_bins stays auto-256, robust_scale stays auto-off).
    m_ov_rl = _train_model(X_tr, y_tr, {**base, "quant_mode": "fixedpoint", "quant_train_renew_leaf": False}, rounds=10)
    m_ex_rl = _train_model(
        X_tr,
        y_tr,
        {
            **base,
            "quant_mode": "fixedpoint",
            "quant_bins": 256,
            "quant_train_renew_leaf": False,
            "cuda_plan": "auto,robust_scale:off",
        },
        rounds=10,
    )
    assert _model_trees(m_ov_rl) == _model_trees(m_ex_rl)
    assert _model_trees(m_ov_rl) != t_auto


def test_rare_binary_explicit_overrides_cpu():
    _check_explicit_overrides("cpu")


@_REQUIRES_CUDA
def test_rare_binary_explicit_overrides_cuda():
    _check_explicit_overrides("cuda")


def test_rare_binary_stochastic_and_balanced_unchanged_cpu():
    X_tr, y_tr, _, _ = _make_rare_binary(seed=242, pos_fraction=0.02, n_train=2000, n_test=100)
    base = {**_base_params("cpu"), "num_leaves": 31, "max_depth": 5}
    m_stoch_auto = _train_model(X_tr, y_tr, {**base, "quant_mode": "stochastic"}, rounds=10)
    m_stoch_exp = _train_model(
        X_tr,
        y_tr,
        {**base, "quant_mode": "stochastic", "quant_bins": 4, "quant_train_renew_leaf": False},
        rounds=10,
    )
    assert _model_trees(m_stoch_auto) == _model_trees(m_stoch_exp)


@_REQUIRES_CUDA
def test_rare_binary_deterministic_cuda_matches_arm6():
    X_tr, y_tr, _, _ = _make_rare_binary(seed=243, pos_fraction=0.01, n_train=4000, n_test=100)
    base = {**_base_params("cuda"), "num_leaves": 63, "max_depth": 6, "deterministic": True}
    m_auto = _train_model(X_tr, y_tr, base, rounds=15)
    m_arm6 = _train_model(
        X_tr,
        y_tr,
        {
            **base,
            "quant_mode": "fixedpoint",
            "quant_bins": 256,
            "quant_train_renew_leaf": True,
            "cuda_plan": "auto,robust_scale:off",
        },
        rounds=15,
    )
    assert _model_trees(m_auto) == _model_trees(m_arm6)
