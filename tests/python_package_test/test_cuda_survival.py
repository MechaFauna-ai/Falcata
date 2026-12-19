# coding: utf-8
"""Parity, analytical correctness, and metric tests for CPU/CUDA survival_aft & survival_cox (#915)."""

import os

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK") != "cuda",
    reason="CUDA tests require TASK=cuda",
)


def _reference_c_index(times, events, risk_scores):
    """Exact O(N^2) Harrell's C-index reference implementation."""
    n = len(times)
    concordant = 0.0
    tied = 0.0
    comparable = 0.0
    for i in range(n):
        if not events[i]:
            continue
        for j in range(n):
            if times[j] > times[i]:
                comparable += 1.0
                if risk_scores[j] < risk_scores[i]:
                    concordant += 1.0
                elif risk_scores[j] == risk_scores[i]:
                    tied += 1.0
    return (concordant + 0.5 * tied) / comparable if comparable > 0 else 0.5


@pytest.mark.parametrize("dist", ["normal", "logistic", "extreme"])
@pytest.mark.parametrize("weighted", [False, True])
def test_survival_aft_all_censoring_types_cpu_cuda_parity(dist, weighted):
    rng = np.random.default_rng(123)
    n, p = 1500, 10
    X = rng.normal(size=(n, p)).astype(np.float32)
    true_log_t = 1.2 + 0.7 * X[:, 0] - 0.5 * X[:, 1] + 0.3 * X[:, 2] * X[:, 3]
    true_t = np.exp(true_log_t + rng.normal(0, 0.4, size=n))

    # Mix uncensored (40%), right-censored (25%), left-censored (15%), interval-censored (20%)
    y_lo = np.empty(n, dtype=np.float32)
    y_hi = np.empty(n, dtype=np.float32)
    u = rng.random(n)
    for i in range(n):
        if u[i] < 0.40:
            y_lo[i] = true_t[i]
            y_hi[i] = true_t[i]
        elif u[i] < 0.65:
            y_lo[i] = max(1e-3, true_t[i] * rng.uniform(0.3, 0.9))
            y_hi[i] = np.inf
        elif u[i] < 0.80:
            y_lo[i] = 0.0
            y_hi[i] = true_t[i] * rng.uniform(1.1, 2.0)
        else:
            y_lo[i] = max(1e-3, true_t[i] * rng.uniform(0.5, 0.95))
            y_hi[i] = true_t[i] * rng.uniform(1.05, 1.8)

    w = rng.uniform(0.5, 2.0, size=n).astype(np.float32) if weighted else None

    ds_cpu = flc.Dataset(X, y_lo, weight=w, label_upper_bound=y_hi, params={"device_type": "cpu", "verbose": -1})
    ds_gpu = flc.Dataset(X, y_lo, weight=w, label_upper_bound=y_hi, params={"device_type": "cuda", "verbose": -1})

    common = {
        "objective": "survival_aft",
        "aft_loss_distribution": dist,
        "aft_loss_distribution_scale": 1.2,
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "learning_rate": 0.08,
        "lambda_l2": 1.0,
        "seed": 42,
        "verbose": -1,
    }
    m_cpu = flc.train({**common, "device_type": "cpu"}, ds_cpu, num_boost_round=25)
    m_gpu = flc.train({**common, "device_type": "cuda", "quant_mode": "none"}, ds_gpu, num_boost_round=25)
    m_stoch = flc.train({**common, "device_type": "cuda", "quant_mode": "stochastic"}, ds_gpu, num_boost_round=25)
    m_fixed = flc.train({**common, "device_type": "cuda", "quant_mode": "fixedpoint"}, ds_gpu, num_boost_round=25)

    p_cpu = m_cpu.predict(X)
    p_gpu = m_gpu.predict(X)
    p_stoch = m_stoch.predict(X)
    p_fixed = m_fixed.predict(X)

    for p_arr in (p_gpu, p_stoch, p_fixed):
        assert np.all(np.isfinite(p_arr))
        assert np.all(p_arr > 0)
    # Exact CPU vs CUDA noquant parity in log-time space
    assert float(np.max(np.abs(np.log(p_cpu) - np.log(p_gpu)))) < 1e-4

    # Model text reload preserves survival_aft exp output transform
    m_reload = flc.Booster(model_str=m_gpu.model_to_string())
    np.testing.assert_allclose(m_reload.predict(X), p_gpu, rtol=1e-6, atol=1e-6)


def test_survival_aft_signed_label_equivalence():
    """Signed labels (>0 event, <0 right-censored) must match explicit label_upper_bound bit-for-bit."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(800, 6)).astype(np.float32)
    t = np.exp(0.5 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(0, 0.3, size=800)).astype(np.float32)
    ev = rng.random(800) < 0.65
    y_signed = np.where(ev, t, -t).astype(np.float32)
    y_upper = np.where(ev, t, np.inf).astype(np.float32)

    ds_signed = flc.Dataset(X, y_signed, params={"device_type": "cuda", "verbose": -1})
    ds_bounds = flc.Dataset(X, t, params={"device_type": "cuda", "verbose": -1}).construct()
    ds_bounds.set_field("label_upper_bound", y_upper)

    params = {
        "device_type": "cuda",
        "quant_mode": "none",
        "objective": "survival:aft",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": 1.0,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "verbose": -1,
    }
    m1 = flc.train(params, ds_signed, num_boost_round=20)
    m2 = flc.train(params, ds_bounds, num_boost_round=20)
    np.testing.assert_allclose(m1.predict(X), m2.predict(X), rtol=1e-6, atol=1e-6)


def test_survival_cox_exact_analytical_breslow_leaves():
    """Verify exact Breslow partial likelihood gradient and diagonal Hessian match XGBoost survival:cox."""
    X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    y = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    for dev in ["cpu", "cuda"]:
        m = flc.train(
            {
                "device_type": dev,
                "quant_mode": "none",
                "objective": "survival_cox",
                "num_leaves": 2,
                "min_data_in_leaf": 1,
                "min_sum_hessian_in_leaf": 0.0,
                "lambda_l2": 0.0,
                "learning_rate": 1.0,
                "verbose": -1,
            },
            flc.Dataset(X, y, params={"min_data_in_bin": 1, "verbose": -1}),
            num_boost_round=1,
        )
        log_pred = np.log(m.predict(X))
        # Exact analytical Breslow leaf values (verified against XGBoost 3.4.2):
        # split {0} vs {1,2,3} -> +4.0 and -0.43373494
        np.testing.assert_allclose(log_pred, [4.0, -0.43373494, -0.43373494, -0.43373494], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("weighted", [False, True])
def test_survival_cox_ties_and_censoring_cpu_cuda_parity(weighted):
    rng = np.random.default_rng(314)
    n, p = 2000, 12
    X = rng.normal(size=(n, p)).astype(np.float32)
    lin = 0.8 * X[:, 0] - 0.6 * X[:, 1] + 0.4 * X[:, 2]
    # Exponential hazard model with quantized discrete times to exercise Breslow tie groups heavily
    raw_t = -np.log(rng.uniform(1e-4, 1.0, size=n)) / np.exp(lin)
    cens_t = -np.log(rng.uniform(1e-4, 1.0, size=n)) / 0.8
    obs_t = np.maximum(1.0, np.round(np.minimum(raw_t, cens_t) * 20.0)).astype(np.float32)
    ev = raw_t <= cens_t
    y = np.where(ev, obs_t, -obs_t).astype(np.float32)
    w = rng.uniform(0.5, 2.5, size=n).astype(np.float32) if weighted else None

    ds_cpu = flc.Dataset(X, y, weight=w, params={"device_type": "cpu", "verbose": -1})
    ds_gpu = flc.Dataset(X, y, weight=w, params={"device_type": "cuda", "verbose": -1})
    common = {
        "objective": "survival:cox",
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "learning_rate": 0.08,
        "lambda_l2": 1.0,
        "seed": 42,
        "verbose": -1,
    }
    m_cpu = flc.train({**common, "device_type": "cpu"}, ds_cpu, num_boost_round=30)
    m_gpu = flc.train({**common, "device_type": "cuda", "quant_mode": "none"}, ds_gpu, num_boost_round=30)
    m_stoch = flc.train({**common, "device_type": "cuda", "quant_mode": "stochastic"}, ds_gpu, num_boost_round=30)
    m_fixed = flc.train({**common, "device_type": "cuda", "quant_mode": "fixedpoint"}, ds_gpu, num_boost_round=30)

    p_cpu = m_cpu.predict(X)
    p_gpu = m_gpu.predict(X)
    p_stoch = m_stoch.predict(X)
    p_fixed = m_fixed.predict(X)

    for p_arr in (p_gpu, p_stoch, p_fixed):
        assert np.all(np.isfinite(p_arr))
        assert np.all(p_arr > 0)
    assert float(np.max(np.abs(np.log(p_cpu) - np.log(p_gpu)))) < 1e-4

    # High concordance on true signal
    c_gpu = _reference_c_index(obs_t, ev, p_gpu)
    c_stoch = _reference_c_index(obs_t, ev, p_stoch)
    assert c_gpu > 0.72
    assert c_stoch > 0.72

    # Reload round-trip
    m_reload = flc.Booster(model_str=m_gpu.model_to_string())
    np.testing.assert_allclose(m_reload.predict(X), p_gpu, rtol=1e-6, atol=1e-6)


def test_survival_metrics_and_fenwick_c_index_exactness():
    """Verify O(N log N) Fenwick c_index matches brute-force O(N^2) reference and works for early stopping."""
    rng = np.random.default_rng(55)
    n = 400
    X = rng.normal(size=(n, 6)).astype(np.float32)
    lin = 0.9 * X[:, 0] - 0.7 * X[:, 1]
    t = np.maximum(1.0, np.round(np.exp(1.0 - lin + rng.normal(0, 0.4, size=n)) * 5.0)).astype(np.float32)
    ev = rng.random(n) < 0.7
    y = np.where(ev, t, -t).astype(np.float32)

    X_tr, y_tr = X[:300], y[:300]
    X_va, y_va, t_va, ev_va = X[300:], y[300:], t[300:], ev[300:]

    for obj, nll_name, higher_is_risk in [
        ("survival_cox", "cox_nll", True),
        ("survival_aft", "aft_nll", False),
    ]:
        ds_tr = flc.Dataset(X_tr, y_tr, params={"device_type": "cuda", "verbose": -1})
        ds_va = flc.Dataset(X_va, y_va, reference=ds_tr, params={"device_type": "cuda", "verbose": -1})
        evals = {}
        m = flc.train(
            {
                "device_type": "cuda",
                "quant_mode": "none",
                "objective": obj,
                "metric": [nll_name, "c_index"],
                "num_leaves": 15,
                "learning_rate": 0.1,
                "verbose": -1,
            },
            ds_tr,
            num_boost_round=15,
            valid_sets=[ds_va],
            valid_names=["val"],
            callbacks=[flc.record_evaluation(evals)],
        )
        assert nll_name in evals["val"]
        assert "c_index" in evals["val"]
        # Validation loss should decrease from iter 1 to iter 15
        assert evals["val"][nll_name][-1] < evals["val"][nll_name][0]
        # Exact C-index match against brute-force reference
        pred_va = m.predict(X_va)
        risk_va = pred_va if higher_is_risk else -pred_va
        ref_c = _reference_c_index(t_va, ev_va, risk_va)
        np.testing.assert_allclose(evals["val"]["c_index"][-1], ref_c, atol=1e-10)


def test_survival_validation_guards():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4)).astype(np.float32)
    y = np.ones(50, dtype=np.float32)

    with pytest.raises(flc.basic.FalcataError, match="Unknown aft_loss_distribution"):
        flc.train(
            {"objective": "survival_aft", "aft_loss_distribution": "laplace", "verbose": -1}, flc.Dataset(X, y), 2
        )

    y_zero = y.copy()
    y_zero[3] = 0.0
    with pytest.raises(flc.basic.FalcataError, match="Invalid survival_cox label"):
        flc.train({"objective": "survival_cox", "verbose": -1}, flc.Dataset(X, y_zero), 2)

    ds_inv = flc.Dataset(X, np.full(50, 5.0, dtype=np.float32), label_upper_bound=np.full(50, 2.0, dtype=np.float32))
    with pytest.raises(flc.basic.FalcataError, match="Invalid survival_aft bounds"):
        flc.train({"objective": "survival_aft", "verbose": -1}, ds_inv, 2)
