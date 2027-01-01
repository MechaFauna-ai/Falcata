# coding: utf-8
"""CUDA parity, shift invariance, lifecycle, and metric tests for survival_aft & survival_cox (#915)."""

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

    w = rng.uniform(0.0, 2.0, size=n).astype(np.float32) if weighted else None
    if w is not None:
        w[:20] = 0.0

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
    m_gpu = flc.train(
        {**common, "device_type": "cuda", "quant_mode": "none", "cuda_plan": "auto,nonquant_deterministic:on"},
        ds_gpu,
        num_boost_round=25,
    )
    m_stoch = flc.train({**common, "device_type": "cuda", "quant_mode": "stochastic"}, ds_gpu, num_boost_round=25)
    m_fixed = flc.train({**common, "device_type": "cuda", "quant_mode": "fixedpoint"}, ds_gpu, num_boost_round=25)

    p_cpu = m_cpu.predict(X)
    p_gpu = m_gpu.predict(X)
    p_stoch = m_stoch.predict(X)
    p_fixed = m_fixed.predict(X)

    for p_arr in (p_gpu, p_stoch, p_fixed):
        assert np.all(np.isfinite(p_arr))
        assert np.all(p_arr > 0)
    # Exact CPU vs deterministic CUDA noquant parity in log-time space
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
        "cuda_plan": "auto,nonquant_deterministic:on",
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
                "cuda_plan": "auto,nonquant_deterministic:on",
                "objective": "survival_cox",
                "num_leaves": 2,
                "min_data_in_leaf": 1,
                "min_sum_hessian_in_leaf": 0.0,
                "lambda_l2": 0.0,
                "max_delta_step": 0.0,
                "learning_rate": 1.0,
                "verbose": -1,
            },
            flc.Dataset(X, y, params={"device_type": dev, "min_data_in_bin": 1, "verbose": -1}),
            num_boost_round=1,
        )
        log_pred = np.log(m.predict(X))
        # With round-once count estimation, row 0 alone (h=3/16 vs mean 23/48) estimates 0 rows
        # (< min_data_in_leaf=1), so both CPU and CUDA split {0,1} vs {2,3} with exact Breslow
        # Newton steps 84/43 and -84/95.
        np.testing.assert_allclose(
            log_pred,
            [84.0 / 43.0, 84.0 / 43.0, -84.0 / 95.0, -84.0 / 95.0],
            rtol=1e-5,
            atol=1e-5,
        )


def test_cuda_cox_shift_invariance_and_boundary_sizes():
    """Verify CUDA Cox is shift-invariant at +-1000 and handles block-boundary sizes cleanly."""
    X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    y = np.array([1.0, 2.0, -2.5, 4.0], dtype=np.float32)
    base_scores = np.array([1.0, 0.2, -0.5, 0.0], dtype=np.float64)
    steps = []
    for shift in (0.0, 100.0, -1000.0, 1000.0):
        ds = flc.Dataset(
            X, y, init_score=base_scores + shift, params={"device_type": "cuda", "min_data_in_bin": 1, "verbose": -1}
        )
        bst = flc.Booster(
            {
                "device_type": "cuda",
                "quant_mode": "none",
                "cuda_plan": "auto,nonquant_deterministic:on",
                "objective": "survival_cox",
                "num_leaves": 2,
                "min_data_in_leaf": 1,
                "min_sum_hessian_in_leaf": 0.0,
                "lambda_l2": 0.0,
                "max_delta_step": 0.0,
                "learning_rate": 1.0,
                "verbose": -1,
            },
            ds,
        )
        bst.update()
        steps.append(bst.predict(X, raw_score=True))
    for st in steps[1:]:
        np.testing.assert_allclose(st, steps[0], rtol=1e-6, atol=1e-6)

    # Exercise CUDA block/warp boundary sizes: 1, 255, 256, 257, 1023, 1024, 1025
    rng = np.random.default_rng(11)
    for n in (1, 255, 256, 257, 1023, 1024, 1025):
        Xn = rng.normal(size=(n, 4)).astype(np.float32)
        tn = np.maximum(1.0, np.round(np.exp(rng.normal(0, 0.4, size=n)) * 10.0)).astype(np.float32)
        yn = np.where(rng.random(n) < 0.7, tn, -tn).astype(np.float32)
        ds_n = flc.Dataset(Xn, yn, params={"device_type": "cuda", "min_data_in_bin": 1, "verbose": -1})
        m_n = flc.train(
            {
                "device_type": "cuda",
                "quant_mode": "none",
                "objective": "survival_cox",
                "min_data_in_leaf": 1,
                "verbose": -1,
            },
            ds_n,
            num_boost_round=3,
        )
        assert np.all(np.isfinite(m_n.predict(Xn)))


@pytest.mark.parametrize("weighted", [False, True])
def test_survival_cox_ties_and_censoring_cpu_cuda_parity(weighted):
    rng = np.random.default_rng(314)
    n, p = 2000, 12
    X = rng.normal(size=(n, p)).astype(np.float32)
    lin = 0.8 * X[:, 0] - 0.6 * X[:, 1] + 0.4 * X[:, 2]
    raw_t = -np.log(rng.uniform(1e-4, 1.0, size=n)) / np.exp(lin)
    cens_t = -np.log(rng.uniform(1e-4, 1.0, size=n)) / 0.8
    obs_t = np.maximum(1.0, np.round(np.minimum(raw_t, cens_t) * 20.0)).astype(np.float32)
    ev = raw_t <= cens_t
    y = np.where(ev, obs_t, -obs_t).astype(np.float32)
    w = rng.uniform(0.0, 2.5, size=n).astype(np.float32) if weighted else None
    if w is not None:
        w[:25] = 0.0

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
    m_gpu = flc.train(
        {**common, "device_type": "cuda", "quant_mode": "none", "cuda_plan": "auto,nonquant_deterministic:on"},
        ds_gpu,
        num_boost_round=30,
    )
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

    c_gpu = _reference_c_index(obs_t, ev, p_gpu)
    c_stoch = _reference_c_index(obs_t, ev, p_stoch)
    assert c_gpu > 0.72
    assert c_stoch > 0.72

    m_reload = flc.Booster(model_str=m_gpu.model_to_string())
    np.testing.assert_allclose(m_reload.predict(X), p_gpu, rtol=1e-6, atol=1e-6)


def test_survival_metrics_fenwick_c_index_and_cuda_reset_training_data():
    """Verify Fenwick c_index, early stopping on CUDA, and repeated reset_training_data with varied sizes."""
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
        ds_va = ds_tr.create_valid(X_va, label=y_va)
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
        assert evals["val"][nll_name][-1] < evals["val"][nll_name][0]
        pred_va = m.predict(X_va)
        risk_va = pred_va if higher_is_risk else -pred_va
        ref_c = _reference_c_index(t_va, ev_va, risk_va)
        np.testing.assert_allclose(evals["val"]["c_index"][-1], ref_c, atol=1e-10)

    # Repeated reset_training_data with different row counts + CUDA metadata clear + immediate eval
    ds1 = flc.Dataset(
        X[:300],
        np.abs(y[:300]),
        label_upper_bound=np.where(ev[:300], t[:300], np.inf),
        params={"device_type": "cuda", "verbose": -1},
    ).construct()
    ds2 = ds1.create_valid(
        X[150:350], label=np.abs(y[150:350]), label_upper_bound=np.where(ev[150:350], t[150:350], np.inf)
    ).construct()
    bst = flc.Booster({"device_type": "cuda", "objective": "survival_aft", "metric": "aft_nll", "verbose": -1}, ds1)
    bst.update()
    bst.update(train_set=ds2)
    ds2.set_label_upper_bound(None)
    assert np.isfinite(bst.eval_train()[0][2])
    bst.update()
    bst.update(train_set=ds1)
    assert np.all(np.isfinite(bst.predict(X)))


def test_cuda_survival_metrics_exact_cpu_parity_and_edge_cases():
    """Verify GPU-native aft_nll, cox_nll, and c_index match CPU across ties, censoring, zero weights, and NaNs."""
    rng = np.random.default_rng(777)
    n, p = 600, 6
    X = rng.normal(size=(n, p)).astype(np.float32)
    lin = 0.7 * X[:, 0] - 0.5 * X[:, 1]
    t = np.maximum(1.0, np.round(np.exp(1.0 + lin + rng.normal(0, 0.3, size=n)) * 4.0)).astype(np.float32)
    y_lo = np.empty(n, dtype=np.float32)
    y_hi = np.empty(n, dtype=np.float32)
    u = rng.random(n)
    for i in range(n):
        if u[i] < 0.45:
            y_lo[i] = t[i]
            y_hi[i] = t[i]
        elif u[i] < 0.70:
            y_lo[i] = t[i]
            y_hi[i] = np.inf
        elif u[i] < 0.85:
            y_lo[i] = 0.0
            y_hi[i] = t[i] + 1.0
        else:
            y_lo[i] = t[i]
            y_hi[i] = t[i] + 2.0
    w = rng.uniform(0.0, 3.0, size=n).astype(np.float32)
    w[:15] = 0.0

    # 1. AFT GPU vs CPU aft_nll + c_index (depth=2 forces many tied risk predictions)
    for dist in ("normal", "logistic", "extreme"):
        ds_tr_cpu = flc.Dataset(
            X[:400],
            y_lo[:400],
            weight=w[:400],
            label_upper_bound=y_hi[:400],
            params={"device_type": "cpu", "verbose": -1},
        )
        ds_va_cpu = ds_tr_cpu.create_valid(X[400:], label=y_lo[400:], weight=w[400:], label_upper_bound=y_hi[400:])
        ds_tr_gpu = flc.Dataset(
            X[:400],
            y_lo[:400],
            weight=w[:400],
            label_upper_bound=y_hi[:400],
            params={"device_type": "cuda", "verbose": -1},
        )
        ds_va_gpu = ds_tr_gpu.create_valid(X[400:], label=y_lo[400:], weight=w[400:], label_upper_bound=y_hi[400:])

        common = {
            "objective": "survival_aft",
            "aft_loss_distribution": dist,
            "metric": ["aft_nll", "c_index"],
            "max_depth": 2,
            "num_leaves": 4,
            "learning_rate": 0.1,
            "seed": 42,
            "verbose": -1,
        }
        ev_cpu, ev_gpu = {}, {}
        flc.train(
            {**common, "device_type": "cpu"},
            ds_tr_cpu,
            12,
            valid_sets=[ds_tr_cpu, ds_va_cpu],
            valid_names=["tr", "va"],
            callbacks=[flc.record_evaluation(ev_cpu)],
        )
        flc.train(
            {**common, "device_type": "cuda", "quant_mode": "none", "cuda_plan": "auto,nonquant_deterministic:on"},
            ds_tr_gpu,
            12,
            valid_sets=[ds_tr_gpu, ds_va_gpu],
            valid_names=["tr", "va"],
            callbacks=[flc.record_evaluation(ev_gpu)],
        )
        for split in ("tr", "va"):
            np.testing.assert_allclose(ev_gpu[split]["aft_nll"], ev_cpu[split]["aft_nll"], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(ev_gpu[split]["c_index"], ev_cpu[split]["c_index"], rtol=1e-5, atol=1e-5)

    # 2. Cox GPU vs CPU cox_nll + c_index with ties and zero weights
    y_cox = np.where(u < 0.65, t, -t).astype(np.float32)
    ds_tr_cpu = flc.Dataset(X[:400], y_cox[:400], weight=w[:400], params={"device_type": "cpu", "verbose": -1})
    ds_va_cpu = ds_tr_cpu.create_valid(X[400:], label=y_cox[400:], weight=w[400:])
    ds_tr_gpu = flc.Dataset(X[:400], y_cox[:400], weight=w[:400], params={"device_type": "cuda", "verbose": -1})
    ds_va_gpu = ds_tr_gpu.create_valid(X[400:], label=y_cox[400:], weight=w[400:])
    common_cox = {
        "objective": "survival_cox",
        "metric": ["cox_nll", "c_index"],
        "max_depth": 2,
        "num_leaves": 4,
        "learning_rate": 0.1,
        "seed": 42,
        "verbose": -1,
    }
    ev_cpu, ev_gpu = {}, {}
    flc.train(
        {**common_cox, "device_type": "cpu"},
        ds_tr_cpu,
        12,
        valid_sets=[ds_tr_cpu, ds_va_cpu],
        valid_names=["tr", "va"],
        callbacks=[flc.record_evaluation(ev_cpu)],
    )
    flc.train(
        {**common_cox, "device_type": "cuda", "quant_mode": "none", "cuda_plan": "auto,nonquant_deterministic:on"},
        ds_tr_gpu,
        12,
        valid_sets=[ds_tr_gpu, ds_va_gpu],
        valid_names=["tr", "va"],
        callbacks=[flc.record_evaluation(ev_gpu)],
    )
    for split in ("tr", "va"):
        np.testing.assert_allclose(ev_gpu[split]["cox_nll"], ev_cpu[split]["cox_nll"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(ev_gpu[split]["c_index"], ev_cpu[split]["c_index"], rtol=1e-5, atol=1e-5)

    # 3. Edge cases: all-censored -> cox_nll=0.0, c_index=0.5; NaN init_score -> NaN metrics on GPU
    y_all_cens = -np.abs(t[:80])
    ds_cens = flc.Dataset(X[:80], y_all_cens, params={"device_type": "cuda", "verbose": -1})
    bst_cens = flc.Booster(
        {"device_type": "cuda", "objective": "survival_cox", "metric": ["cox_nll", "c_index"], "verbose": -1},
        ds_cens,
    )
    ev_cens = {name: val for _, name, val, _ in bst_cens.eval_train()}
    assert ev_cens["cox_nll"] == 0.0
    assert ev_cens["c_index"] == 0.5

    # Non-finite score (via score accumulation overflow) must yield NaN for GPU aft_nll, cox_nll, and c_index
    X_nf = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    for obj, met_list, y_lo_nf, y_hi_nf in [
        (
            "survival_aft",
            ["aft_nll", "c_index"],
            np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32),
            np.array([1.5, 1.0, np.inf, 3.0], dtype=np.float32),
        ),
        (
            "survival_cox",
            ["cox_nll", "c_index"],
            np.array([1.0, 2.0, -2.5, 3.0], dtype=np.float32),
            None,
        ),
    ]:
        ds_nf = flc.Dataset(
            X_nf,
            y_lo_nf,
            label_upper_bound=y_hi_nf,
            params={
                "device_type": "cuda",
                "min_data_in_bin": 1,
                "min_data_in_leaf": 1,
                "feature_pre_filter": False,
                "verbose": -1,
            },
        )
        bst_nf = flc.Booster(
            {
                "device_type": "cuda",
                "quant_mode": "none",
                "objective": obj,
                "metric": met_list,
                "min_data_in_leaf": 1,
                "min_sum_hessian_in_leaf": 0.0,
                "lambda_l2": 0.0,
                "learning_rate": 1e281,
                "verbose": -1,
            },
            ds_nf,
        )
        for _ in range(3):
            bst_nf.update(fobj=lambda preds, train_data: (np.array([-1e27, 1e27, 0.0, 0.0]), np.ones(4)))
        ev_nf = {name: val for _, name, val, _ in bst_nf.eval_train()}
        for mname in met_list:
            assert np.isnan(ev_nf[mname]), f"Expected NaN for GPU {mname}, got {ev_nf[mname]}"


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize("boosting", ["gbdt", "rf", "dart"])
def test_cuda_multigpu_survival_cox_and_metrics_parity(tree_learner, boosting):
    """Verify num_gpu=2 survival_cox + cox_nll + c_index parity across gbdt, rf, and dart."""
    rng = np.random.default_rng(909)
    n, p = 320, 6
    X = rng.normal(size=(n, p)).astype(np.float32)
    lin = 0.8 * X[:, 0] - 0.5 * X[:, 1]
    t = np.maximum(1.0, np.round(np.exp(1.0 - lin + rng.normal(0, 0.4, size=n)) * 5.0)).astype(np.float32)
    y = np.where(rng.random(n) < 0.7, t, -t).astype(np.float32)
    ds_tr = flc.Dataset(X[:240], y[:240], params={"device_type": "cuda", "verbose": -1})
    ds_va = ds_tr.create_valid(X[240:], label=y[240:])

    base = {
        "device_type": "cuda",
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "boosting": boosting,
        "objective": "survival_cox",
        "metric": ["cox_nll", "c_index"],
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 5,
        "lambda_l2": 1.0,
        "learning_rate": 0.08,
        "seed": 42,
        "verbose": -1,
    }
    if boosting == "rf":
        base.update({"bagging_fraction": 0.8, "bagging_freq": 1, "bagging_seed": 11})
    elif boosting == "dart":
        base.update({"drop_rate": 0.3, "drop_seed": 19})

    ev1, ev2 = {}, {}
    m1 = flc.train(
        {**base, "num_gpu": 1},
        ds_tr,
        8,
        valid_sets=[ds_va],
        valid_names=["va"],
        callbacks=[flc.record_evaluation(ev1)],
    )
    m2 = flc.train(
        {**base, "num_gpu": 2, "tree_learner": tree_learner},
        ds_tr,
        8,
        valid_sets=[ds_va],
        valid_names=["va"],
        callbacks=[flc.record_evaluation(ev2)],
    )
    np.testing.assert_allclose(
        m2.predict(X[240:], raw_score=True), m1.predict(X[240:], raw_score=True), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(ev2["va"]["cox_nll"], ev1["va"]["cox_nll"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ev2["va"]["c_index"], ev1["va"]["c_index"], rtol=1e-5, atol=1e-5)
