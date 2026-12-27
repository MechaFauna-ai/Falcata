"""Tests for native CPU and CUDA Focal Loss objective and binary_focal metric (#832)."""

import os

import numpy as np
import pytest

import falcata as flc

_HAS_CUDA = os.getenv("TASK", "") == "cuda"
_DEVICES = ["cpu", "cuda"] if _HAS_CUDA else ["cpu"]


def _make_imbalanced_binary(n=4000, f=12, pos_rate=0.05, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, f)).astype(np.float32)
    w = rng.standard_normal(f).astype(np.float32)
    logits = X @ w + 0.4 * (X[:, 0] * X[:, 1])
    thresh = np.quantile(logits, 1.0 - pos_rate)
    y = (logits + 0.5 * rng.standard_normal(n) > thresh).astype(np.float32)
    return X, y


def _focal_gh_reference(z, y, gamma, sigmoid=1.0, alpha=-1.0):
    sgn = 2.0 * y - 1.0
    x = sgn * sigmoid * z
    log_pt = -np.logaddexp(0.0, -x)
    pt = np.exp(log_pt)
    qt = np.exp(-np.logaddexp(0.0, x))
    qg = qt**gamma
    g = sgn * sigmoid * qg * (gamma * pt * log_pt - qt)
    h_exact = (sigmoid**2) * pt * qg * (gamma * (qt - gamma * pt) * log_pt + (2.0 * gamma + 1.0) * qt)
    h_gn = (sigmoid**2) * pt * qg * qt
    h = np.maximum(h_exact, h_gn)
    if alpha >= 0.0:
        w = np.where(y > 0, alpha, 1.0 - alpha)
        g = g * w
        h = h * w
    return g, h


def test_focal_reference_matches_finite_differences():
    """Verify exact analytical Focal gradient and convex-region Hessian match finite differences."""
    eps = 1e-5
    for gamma in (0.0, 0.5, 1.0, 2.0, 5.0):
        for sigmoid in (0.5, 1.0, 2.0):
            for y in (0.0, 1.0):
                zs = np.linspace(-8.0, 8.0, 33)
                g, h = _focal_gh_reference(zs, np.full_like(zs, y), gamma=gamma, sigmoid=sigmoid)

                def _loss(z_arr, y_val=y, s_val=sigmoid, g_val=gamma):
                    sgn = 2.0 * y_val - 1.0
                    x = sgn * s_val * z_arr
                    log_pt = -np.logaddexp(0.0, -x)
                    qt = np.exp(-np.logaddexp(0.0, x))
                    return -(qt**g_val) * log_pt

                fd_g = (_loss(zs + eps) - _loss(zs - eps)) / (2.0 * eps)
                fd_h = (_loss(zs + eps) - 2.0 * _loss(zs) + _loss(zs - eps)) / (eps**2)
                np.testing.assert_allclose(g, fd_g, rtol=1e-6, atol=1e-7)
                # Strictly positive everywhere; equals exact 2nd derivative in the convex region (x >= -1).
                assert np.all(h > 0.0)
                convex = (2.0 * y - 1.0) * sigmoid * zs >= -1.0
                np.testing.assert_allclose(h[convex], fd_h[convex], rtol=1e-4, atol=1e-4)


def test_focal_model_serialization_roundtrip():
    """Models trained with objective='focal' serialize as standard sigmoid binary models and round-trip cleanly."""
    X, y = _make_imbalanced_binary(n=1500, f=8, pos_rate=0.08, seed=71)
    params = {
        "objective": "focal",
        "focal_gamma": 2.0,
        "focal_alpha": 0.25,
        "device_type": "cuda" if _HAS_CUDA else "cpu",
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y, params=params, free_raw_data=True).construct()
    bst = flc.train(params, ds, num_boost_round=10)
    model_str = bst.model_to_string()
    assert "objective=binary sigmoid:1" in model_str
    reloaded = flc.Booster(model_str=model_str)
    np.testing.assert_allclose(reloaded.predict(X), bst.predict(X), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0, 2.0, 5.0])
@pytest.mark.parametrize("alpha", [-1.0, 0.25, 0.75])
@pytest.mark.parametrize("sigmoid", [0.5, 1.0, 2.0])
def test_focal_exact_stump_step_matches_analytical_and_finite_diff(device, gamma, alpha, sigmoid):
    """A 1-leaf (stump) tree's leaf value must match -sum(g)/(sum(h)+lambda_l2) from exact Focal derivatives."""
    rng = np.random.default_rng(7)
    n = 200
    X = np.zeros((n, 1), dtype=np.float32)
    X[n // 2 :, 0] = 1.0
    y = np.concatenate(
        [
            (rng.random(n // 2) < 0.15).astype(np.float32),
            (rng.random(n - n // 2) < 0.85).astype(np.float32),
        ]
    )
    init_scores = rng.uniform(-6.0, 6.0, size=n).astype(np.float64)

    l2 = 1.0
    lr = 0.5
    params = {
        "objective": "binary",
        "device_type": device,
        "focal_gamma": gamma,
        "focal_alpha": alpha,
        "sigmoid": sigmoid,
        "boost_from_average": False,
        "learning_rate": lr,
        "lambda_l2": l2,
        "num_leaves": 2,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "min_gain_to_split": 0.0,
        "quant_mode": "none",
        "deterministic": True,
        "max_delta_step": 0.0,
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y, init_score=init_scores, params=params, free_raw_data=True).construct()
    bst = flc.train(params, ds, num_boost_round=1)
    tree = bst.dump_model()["tree_info"][0]["tree_structure"]
    left_val = tree["left_child"]["leaf_value"]
    right_val = tree["right_child"]["leaf_value"]

    g_ref, h_ref = _focal_gh_reference(init_scores, y, gamma=gamma, sigmoid=sigmoid, alpha=alpha)
    exp_left = -lr * float(np.sum(g_ref[: n // 2])) / (float(np.sum(h_ref[: n // 2])) + l2)
    exp_right = -lr * float(np.sum(g_ref[n // 2 :])) / (float(np.sum(h_ref[n // 2 :])) + l2)
    assert np.isfinite(left_val)
    assert np.isfinite(right_val)
    np.testing.assert_allclose(left_val, exp_left, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(right_val, exp_right, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", _DEVICES)
def test_focal_gamma_zero_bit_identical_to_binary(device):
    """focal_gamma=0.0 with focal_alpha=-1.0 must produce the exact same model as standard binary logloss."""
    X, y = _make_imbalanced_binary(n=3000, f=10, pos_rate=0.1, seed=19)
    base = {
        "objective": "binary",
        "device_type": device,
        "max_depth": 5,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "quant_mode": "stochastic" if device == "cuda" else "none",
        "deterministic": device == "cpu",
        "seed": 11,
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y, params=base, free_raw_data=True).construct()
    m_bin = flc.train(base, ds, num_boost_round=15)
    m_foc0 = flc.train({**base, "focal_gamma": 0.0, "focal_alpha": -1.0}, ds, num_boost_round=15)
    assert m_bin.model_to_string().split("end of trees")[0] == m_foc0.model_to_string().split("end of trees")[0]
    np.testing.assert_array_equal(m_bin.predict(X), m_foc0.predict(X))


@pytest.mark.parametrize("device", _DEVICES)
def test_focal_objective_alias_defaults_and_override(device):
    """objective='focal' defaults focal_gamma=2.0 and metric='binary_focal', while honoring explicit overrides."""
    X, y = _make_imbalanced_binary(n=2500, f=10, pos_rate=0.08, seed=23)
    common = {
        "device_type": device,
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "quant_mode": "none",
        "deterministic": True,
        "seed": 5,
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y, params=common, free_raw_data=True).construct()
    evals_alias = {}
    m_alias = flc.train(
        {**common, "objective": "focal"},
        ds,
        num_boost_round=10,
        valid_sets=[ds],
        callbacks=[flc.record_evaluation(evals_alias)],
    )
    assert "binary_focal" in evals_alias["training"]
    assert evals_alias["training"]["binary_focal"][-1] < evals_alias["training"]["binary_focal"][0]

    m_explicit = flc.train(
        {**common, "objective": "binary", "focal_gamma": 2.0, "metric": "binary_focal"},
        ds,
        num_boost_round=10,
    )
    np.testing.assert_allclose(m_alias.predict(X), m_explicit.predict(X), rtol=1e-12, atol=1e-12)

    # Explicit focal_gamma on objective='focal' must not be overwritten by the 2.0 default.
    m_g1_alias = flc.train({**common, "objective": "focal", "focal_gamma": 1.0}, ds, num_boost_round=10)
    m_g1_bin = flc.train({**common, "objective": "binary", "focal_gamma": 1.0}, ds, num_boost_round=10)
    np.testing.assert_allclose(m_g1_alias.predict(X), m_g1_bin.predict(X), rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA build (TASK=cuda)")
@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("alpha", [-1.0, 0.25])
@pytest.mark.parametrize("weighted", [False, True])
def test_focal_cpu_cuda_parity_and_metric(gamma, alpha, weighted):
    """CPU and CUDA Focal Loss training and binary_focal metric must match closely across gamma/alpha/weights."""
    X, y = _make_imbalanced_binary(n=3000, f=10, pos_rate=0.06, seed=31)
    rng = np.random.default_rng(31)
    w = rng.uniform(0.5, 2.0, size=len(y)).astype(np.float32) if weighted else None

    def _run(device, extra=None):
        p = {
            "objective": "binary",
            "metric": "binary_focal",
            "focal_gamma": gamma,
            "focal_alpha": alpha,
            "device_type": device,
            "max_depth": 4,
            "num_leaves": 15,
            "learning_rate": 0.1,
            "quant_mode": "none",
            "deterministic": True,
            "seed": 13,
            "verbosity": -1,
            **(extra or {}),
        }
        ds = flc.Dataset(X, label=y, weight=w, params=p, free_raw_data=True).construct()
        ev = {}
        m = flc.train(p, ds, num_boost_round=12, valid_sets=[ds], callbacks=[flc.record_evaluation(ev)])
        return m, ev["training"]["binary_focal"]

    m_cpu, hist_cpu = _run("cpu")
    m_gpu, hist_gpu = _run("cuda")
    np.testing.assert_allclose(m_gpu.predict(X), m_cpu.predict(X), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(hist_gpu, hist_cpu, rtol=1e-4, atol=1e-5)

    # Also verify quantized CUDA path with grad_minmax_fuse ON == OFF bit-identically.
    p_q = {
        "objective": "focal",
        "focal_gamma": gamma,
        "focal_alpha": alpha,
        "device_type": "cuda",
        "max_depth": 5,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "quant_mode": "stochastic",
        "seed": 13,
        "verbosity": -1,
    }
    ds_q = flc.Dataset(X, label=y, weight=w, params=p_q, free_raw_data=True).construct()
    q_on = flc.train({**p_q, "cuda_plan": "auto"}, ds_q, num_boost_round=12)
    q_off = flc.train({**p_q, "cuda_plan": "auto,grad_minmax_fuse:off"}, ds_q, num_boost_round=12)
    assert q_on.model_to_string().split("end of trees")[0] == q_off.model_to_string().split("end of trees")[0]


@pytest.mark.parametrize("device", _DEVICES)
def test_focal_extreme_imbalance_stability_and_probabilities(device):
    """Focal Loss stays finite and converges cleanly on 500:1 extreme imbalance with valid probabilities."""
    X, y = _make_imbalanced_binary(n=10000, f=16, pos_rate=0.002, seed=99)
    params = {
        "objective": "focal",
        "focal_gamma": 2.0,
        "focal_alpha": 0.75,
        "device_type": device,
        "max_depth": 5,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "quant_mode": "stochastic" if device == "cuda" else "none",
        "seed": 42,
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y, params=params, free_raw_data=True).construct()
    ev = {}
    bst = flc.train(params, ds, num_boost_round=25, valid_sets=[ds], callbacks=[flc.record_evaluation(ev)])
    probs = bst.predict(X)
    assert np.all(np.isfinite(probs))
    assert np.all((probs > 0.0) & (probs < 1.0))
    assert ev["training"]["binary_focal"][-1] < ev["training"]["binary_focal"][0]


@pytest.mark.parametrize(
    "bad_params",
    [
        {"focal_gamma": -0.5},
        {"focal_alpha": 0.0},
        {"focal_alpha": 1.0},
        {"focal_alpha": 0.25, "scale_pos_weight": 2.0},
        {"focal_alpha": 0.25, "is_unbalance": True},
    ],
)
def test_focal_invalid_params_raise(bad_params):
    """Invalid focal_gamma / focal_alpha / conflicting imbalance weights must raise."""
    X, y = _make_imbalanced_binary(n=200, f=4, pos_rate=0.2, seed=1)
    params = {"objective": "binary", "device_type": "cpu", "verbosity": -1, **bad_params}

    def _train_bad():
        ds = flc.Dataset(X, label=y, params=params, free_raw_data=True).construct()
        flc.train(params, ds, num_boost_round=1)

    with pytest.raises(flc.basic.FalcataError, match=r"focal_gamma|focal_alpha"):
        _train_bad()


@pytest.mark.parametrize("device", _DEVICES)
def test_focal_reset_parameter_updates_objective_and_metric(device):
    """reset_parameter on focal_gamma / focal_alpha / objective must rebuild active objective & binary_focal metric."""
    X, y = _make_imbalanced_binary(n=2000, f=8, pos_rate=0.1, seed=57)
    base = {
        "objective": "focal",
        "focal_gamma": 2.0,
        "metric": "binary_focal",
        "device_type": device,
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "quant_mode": "none",
        "deterministic": True,
        "seed": 3,
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y, params=base, free_raw_data=True).construct()

    b_const = flc.Booster(base, ds)
    for _ in range(8):
        b_const.update()
    p_const = b_const.predict(X)
    val_const = b_const.eval_train()[0][2]
    del b_const

    b_reset = flc.Booster(base, ds)
    for i in range(8):
        if i == 3:
            b_reset.reset_parameter({"focal_gamma": 0.5, "focal_alpha": 0.25})
        b_reset.update()
    p_reset = b_reset.predict(X)
    val_reset = b_reset.eval_train()[0][2]
    del b_reset
    assert not np.allclose(p_reset, p_const)
    assert np.isfinite(val_reset)
    assert val_reset != val_const

    # Switching objective away from 'focal' (implicit gamma=2.0) to 'binary' must reset focal_gamma to 0.0.
    base_implicit = {k: v for k, v in base.items() if k != "focal_gamma"}
    b_switch = flc.Booster(base_implicit, ds)
    b_switch.update()
    b_switch.reset_parameter({"objective": "binary"})
    for _ in range(4):
        b_switch.update()
    p_switch = b_switch.predict(X)
    del b_switch

    b_stay = flc.Booster(base_implicit, ds)
    for _ in range(5):
        b_stay.update()
    p_stay = b_stay.predict(X)
    del b_stay
    assert not np.allclose(p_switch, p_stay)

    # Explicitly configured focal_gamma must be preserved when resetting objective='binary' or 'focal'.
    b_explicit_ref = flc.Booster({**base, "objective": "binary", "focal_gamma": 1.5}, ds)
    for _ in range(5):
        b_explicit_ref.update()
    p_explicit_ref = b_explicit_ref.predict(X)
    del b_explicit_ref

    b_explicit_reset = flc.Booster({**base, "objective": "binary", "focal_gamma": 1.5}, ds)
    b_explicit_reset.update()
    b_explicit_reset.reset_parameter({"objective": "binary"})
    b_explicit_reset.update()
    b_explicit_reset.reset_parameter({"objective": "focal"})
    for _ in range(3):
        b_explicit_reset.update()
    p_explicit_reset = b_explicit_reset.predict(X)
    del b_explicit_reset
    np.testing.assert_allclose(p_explicit_reset, p_explicit_ref, rtol=1e-12, atol=1e-12)

    # Explicitly configured focal_gamma=0.0 must also be preserved when resetting objective='focal'.
    b_zero_ref = flc.Booster({**base, "objective": "binary", "focal_gamma": 0.0}, ds)
    for _ in range(5):
        b_zero_ref.update()
    p_zero_ref = b_zero_ref.predict(X)
    del b_zero_ref

    b_zero_reset = flc.Booster({**base, "objective": "binary", "focal_gamma": 0.0}, ds)
    b_zero_reset.update()
    b_zero_reset.reset_parameter({"objective": "focal"})
    for _ in range(4):
        b_zero_reset.update()
    p_zero_reset = b_zero_reset.predict(X)
    del b_zero_reset
    np.testing.assert_allclose(p_zero_reset, p_zero_ref, rtol=1e-12, atol=1e-12)

    # Rejected focal_alpha=0.0 or conflict reset must roll back config_ so a later valid reset succeeds.
    b_conflict = flc.Booster({**base, "focal_alpha": -1.0}, ds)
    b_conflict.update()
    with pytest.raises(flc.basic.FalcataError, match=r"focal_alpha"):
        b_conflict.reset_parameter({"focal_alpha": 0.0})
    with pytest.raises(flc.basic.FalcataError, match=r"focal_alpha"):
        b_conflict.reset_parameter({"focal_alpha": 0.25, "scale_pos_weight": 2.0})
    b_conflict.reset_parameter({"learning_rate": 0.05})
    b_conflict.update()
    assert np.all(np.isfinite(b_conflict.predict(X)))
    del b_conflict


@pytest.mark.parametrize("device", _DEVICES)
def test_focal_init_score_extreme_alpha_and_weights(device):
    """Dynamic bisection bracketing must find the exact root even when optimal margin |u| > 20."""
    n = 1000
    rng = np.random.default_rng(81)
    X = rng.standard_normal((n, 4)).astype(np.float32)
    y = np.zeros(n, dtype=np.float32)
    y[:10] = 1.0
    # Extreme focal_alpha + tiny gamma puts exact root well below u = -20 (around -23).
    params = {
        "objective": "binary",
        "focal_gamma": 0.01,
        "focal_alpha": 1e-8,
        "boost_from_average": True,
        "device_type": device,
        "max_depth": 3,
        "num_leaves": 7,
        "learning_rate": 0.05,
        "quant_mode": "none",
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y, params=params, free_raw_data=True).construct()
    bst = flc.train(params, ds, num_boost_round=1)
    raw = bst.predict(X, raw_score=True)
    assert np.all(np.isfinite(raw))
    # Root must be well below the old fixed -20.0 clamp.
    assert float(np.mean(raw)) < -21.0


@pytest.mark.parametrize("device", _DEVICES)
def test_focal_extreme_margin_derivatives_stay_finite(device):
    """Extreme raw margins z in [-60, +60] must produce finite, non-NaN leaf steps on CPU and CUDA."""
    n = 120
    X = np.zeros((n, 1), dtype=np.float32)
    X[n // 2 :, 0] = 1.0
    y = np.concatenate([np.zeros(n // 2, dtype=np.float32), np.ones(n // 2, dtype=np.float32)])
    init_scores = np.linspace(-60.0, 60.0, n, dtype=np.float64)
    params = {
        "objective": "focal",
        "focal_gamma": 2.0,
        "device_type": device,
        "boost_from_average": False,
        "learning_rate": 0.1,
        "lambda_l2": 1.0,
        "num_leaves": 2,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "quant_mode": "none",
        "deterministic": True,
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y, init_score=init_scores, params=params, free_raw_data=True).construct()
    bst = flc.train(params, ds, num_boost_round=1)
    preds = bst.predict(X)
    assert np.all(np.isfinite(preds))


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA build (TASK=cuda)")
def test_focal_multiclassova_cpu_cuda_parity():
    """multiclassova with focal_gamma > 0 must match between CPU and CUDA."""
    rng = np.random.default_rng(109)
    n, f = 2400, 10
    X = rng.standard_normal((n, f)).astype(np.float32)
    logits = X[:, :3] + 0.3 * rng.standard_normal((n, 3))
    y = np.argmax(logits, axis=1).astype(np.float32)

    def _run(device):
        p = {
            "objective": "multiclassova",
            "num_class": 3,
            "focal_gamma": 1.5,
            "device_type": device,
            "max_depth": 4,
            "num_leaves": 15,
            "learning_rate": 0.1,
            "quant_mode": "none",
            "deterministic": True,
            "seed": 7,
            "verbosity": -1,
        }
        ds = flc.Dataset(X, label=y, params=p, free_raw_data=True).construct()
        return flc.train(p, ds, num_boost_round=10).predict(X)

    np.testing.assert_allclose(_run("cuda"), _run("cpu"), rtol=1e-4, atol=1e-4)
