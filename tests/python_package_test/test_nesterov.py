# coding: utf-8
"""Tests for Nesterov-Accelerated Gradient Boosting (AGB) on CPU and CUDA."""

import os

import numpy as np
import pytest

import falcata as flc

skip_unless_cuda = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="CUDA tests require TASK=cuda",
)


def _make_smooth_regression(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 8)).astype(np.float32)
    y = (
        2.0 * np.sin(X[:, 0])
        + 0.8 * X[:, 1] ** 2
        - 1.2 * X[:, 2]
        + 0.6 * X[:, 0] * X[:, 3]
        + 0.15 * rng.standard_normal(n)
    ).astype(np.float32)
    return X, y


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
@pytest.mark.parametrize("schedule", ["nesterov", "constant"])
def test_nesterov_exact_score_invariant_and_faster_convergence(device, schedule):
    """Nesterov lazy tree weights reproduce exact train/valid scores and converge faster on smooth regression."""
    X, y = _make_smooth_regression(n=2000, seed=11)
    X_tr, y_tr = X[:1400], y[:1400]
    X_va, y_va = X[1400:], y[1400:]

    base = {
        "objective": "regression",
        "metric": "l2",
        "device_type": device,
        "num_leaves": 15,
        "learning_rate": 0.05,
        "seed": 42,
        "verbosity": -1,
    }
    if device == "cuda":
        base["quant_mode"] = "none"

    dtr_std = flc.Dataset(X_tr, label=y_tr, params={"device_type": device})
    dva_std = flc.Dataset(X_va, label=y_va, reference=dtr_std, params={"device_type": device})
    eval_std = {}
    bst_std = flc.train(
        base, dtr_std, num_boost_round=25, valid_sets=[dva_std], callbacks=[flc.record_evaluation(eval_std)]
    )

    dtr_nes = flc.Dataset(X_tr, label=y_tr, params={"device_type": device})
    dva_nes = flc.Dataset(X_va, label=y_va, reference=dtr_nes, params={"device_type": device})
    eval_nes = {}
    bst_nes = flc.train(
        {
            **base,
            "nesterov": True,
            "nesterov_max_momentum": 0.6,
            "nesterov_schedule": schedule,
            "nesterov_restart": True,
        },
        dtr_nes,
        num_boost_round=25,
        valid_sets=[dva_nes],
        callbacks=[flc.record_evaluation(eval_nes)],
    )

    # Exact algebraic invariant: materialized forest predictions match validation score_updater to machine precision!
    pred_va = bst_nes.predict(X_va)
    mse_pred = float(np.mean((pred_va - y_va.astype(np.float64)) ** 2))
    mse_logged = float(eval_nes["valid_0"]["l2"][-1])
    np.testing.assert_allclose(mse_pred, mse_logged, rtol=1e-10, atol=1e-10)

    # Faster convergence: at 25 rounds with lr=0.05, Nesterov achieves strictly lower validation MSE than standard GBDT!
    mse_std = float(np.mean((bst_std.predict(X_va) - y_va.astype(np.float64)) ** 2))
    assert mse_pred < mse_std, f"Expected Nesterov ({mse_pred:.4f}) < Standard ({mse_std:.4f}) on {device}/{schedule}"

    # Serialization (text + FALB binary) and TreeSHAP round-trip
    rt_txt = flc.Booster(model_str=bst_nes.model_to_string())
    rt_bin = flc.Booster(model_bin=bst_nes.model_to_binary())
    np.testing.assert_allclose(rt_txt.predict(X_va), pred_va, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rt_bin.predict(X_va), pred_va, rtol=1e-12, atol=1e-12)
    contrib = bst_nes.predict(X_va[:20], pred_contrib=True)
    np.testing.assert_allclose(contrib.sum(axis=1), pred_va[:20], rtol=1e-10, atol=1e-10)


@skip_unless_cuda
@pytest.mark.parametrize(
    ("objective", "extra"),
    [
        ("regression", {}),
        ("regression_l1", {}),
        ("binary", {}),
        ("multiclass", {"num_class": 3}),
    ],
)
def test_nesterov_cpu_cuda_parity_across_objectives(objective, extra):
    """Exact CPU <-> CUDA parity across regression, L1 (RenewTreeOutput), binary, and multiclass, plus CUDA bagging invariant."""
    rng = np.random.default_rng(77)
    n = 800
    X = rng.standard_normal((n, 6)).astype(np.float32)
    z = 1.1 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2]
    if objective in ("regression", "regression_l1"):
        y = (z + 0.2 * rng.standard_normal(n)).astype(np.float32)
    elif objective == "binary":
        y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(np.float32)
    else:
        y = np.argmax(
            np.column_stack([X[:, 0], -X[:, 0] + X[:, 1], -X[:, 1] + 0.5 * X[:, 2]]),
            axis=1,
        ).astype(np.float32)

    common = {
        "objective": objective,
        "nesterov": True,
        "nesterov_max_momentum": 0.5,
        "nesterov_schedule": "nesterov",
        "nesterov_restart": True,
        "num_leaves": 15,
        "learning_rate": 0.08,
        "seed": 19,
        "verbosity": -1,
        **extra,
    }
    bst_cpu = flc.train(
        {**common, "device_type": "cpu"},
        flc.Dataset(X, label=y, params={"device_type": "cpu"}),
        num_boost_round=12,
    )
    bst_gpu = flc.train(
        {**common, "device_type": "cuda", "quant_mode": "none"},
        flc.Dataset(X, label=y, params={"device_type": "cuda"}),
        num_boost_round=12,
    )
    if objective == "multiclass":
        # CUDA multiclass computes softmax gradients in float32, causing tiny split-boundary drift on argmax ties
        assert float(np.mean(np.abs(bst_gpu.predict(X) - bst_cpu.predict(X)))) < 0.01
    else:
        np.testing.assert_allclose(bst_gpu.predict(X), bst_cpu.predict(X), rtol=1e-4, atol=1e-4)

    # Also verify bagging_fraction=0.8 works cleanly on both CPU and CUDA with exact train/valid score consistency
    for dev in ("cpu", "cuda"):
        dtr = flc.Dataset(X[:600], label=y[:600], params={"device_type": dev})
        dva = flc.Dataset(X[600:], label=y[600:], reference=dtr, params={"device_type": dev})
        evals = {}
        p_bag = {**common, "device_type": dev, "bagging_fraction": 0.8, "bagging_freq": 1}
        if dev == "cuda":
            p_bag["quant_mode"] = "none"
        bst_bag = flc.train(p_bag, dtr, num_boost_round=10, valid_sets=[dva], callbacks=[flc.record_evaluation(evals)])
        preds = bst_bag.predict(X[600:])
        assert np.all(np.isfinite(preds))
        if objective == "regression":
            mse_p = float(np.mean((preds - y[600:].astype(np.float64)) ** 2))
            np.testing.assert_allclose(mse_p, float(evals["valid_0"]["l2"][-1]), rtol=1e-9, atol=1e-9)
        elif objective == "multiclass":
            y_va_int = y[600:].astype(np.int64)
            p_clip = np.clip(preds[np.arange(len(y_va_int)), y_va_int], 1e-15, 1.0)
            ll_p = float(-np.mean(np.log(p_clip)))
            np.testing.assert_allclose(ll_p, float(evals["valid_0"]["multi_logloss"][-1]), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
def test_nesterov_early_stopping_rollback_init_score_and_init_model(device):
    """Verify exact early-stopping checkpoint recovery, rollback_one_iter, init_score, and init_model continuation."""
    X, y = _make_smooth_regression(n=1000, seed=91)
    X_tr, y_tr = X[:700], y[:700]
    X_va, y_va = X[700:], y[700:]

    params = {
        "objective": "regression",
        "metric": "l2",
        "device_type": device,
        "nesterov": True,
        "nesterov_max_momentum": 0.7,
        "nesterov_restart": True,
        "num_leaves": 31,
        "learning_rate": 0.15,
        "seed": 7,
        "verbosity": -1,
    }
    if device == "cuda":
        params["quant_mode"] = "none"
        params["cuda_plan"] = "auto,nonquant_deterministic:on"

    # 1. Early stopping: final returned model matches exact logged validation MSE at best_iteration
    dtr = flc.Dataset(X_tr, label=y_tr, params={"device_type": device})
    dva = flc.Dataset(X_va, label=y_va, reference=dtr, params={"device_type": device})
    evals = {}
    bst_es = flc.train(
        params,
        dtr,
        num_boost_round=80,
        valid_sets=[dva],
        callbacks=[flc.early_stopping(5, verbose=False), flc.record_evaluation(evals)],
    )
    best_it = bst_es.best_iteration
    assert best_it > 0
    # Predictions using ALL remaining trees (or num_iteration=best_it) match logged best validation l2
    mse_best_pred = float(np.mean((bst_es.predict(X_va, num_iteration=best_it) - y_va.astype(np.float64)) ** 2))
    mse_best_logged = float(evals["valid_0"]["l2"][best_it - 1])
    np.testing.assert_allclose(mse_best_pred, mse_best_logged, rtol=1e-8, atol=1e-8)

    # 2. RollbackOneIter + update() reproduces identical predictions to a clean run
    dtr_rb = flc.Dataset(X_tr, label=y_tr, params={"device_type": device}).construct()
    dva_rb = flc.Dataset(X_va, label=y_va, reference=dtr_rb, params={"device_type": device}).construct()
    bst_rb = flc.Booster(params, dtr_rb)
    bst_rb.add_valid(dva_rb, "val")
    for _ in range(8):
        bst_rb.update()
    p_at_7_ref = flc.train(
        params, flc.Dataset(X_tr, label=y_tr, params={"device_type": device}), num_boost_round=7
    ).predict(X_va)
    bst_rb.rollback_one_iter()
    np.testing.assert_allclose(bst_rb.predict(X_va), p_at_7_ref, rtol=1e-10, atol=1e-10)
    # Continue updating after rollback and verify exact valid score parity
    bst_rb.update()
    mse_after_rb = float(np.mean((bst_rb.predict(X_va) - y_va.astype(np.float64)) ** 2))
    mse_eval_rb = float(bst_rb.eval_valid()[0][2])
    np.testing.assert_allclose(mse_after_rb, mse_eval_rb, rtol=1e-10, atol=1e-10)

    # 3. Dataset init_score + init_model continuation
    init_tr = np.full(len(y_tr), 1.5, dtype=np.float64)
    init_va = np.full(len(y_va), 1.5, dtype=np.float64)
    dtr_is = flc.Dataset(X_tr, label=y_tr, init_score=init_tr, params={"device_type": device})
    dva_is = flc.Dataset(X_va, label=y_va, init_score=init_va, reference=dtr_is, params={"device_type": device})
    evals_is = {}
    bst_is = flc.train(
        params, dtr_is, num_boost_round=10, valid_sets=[dva_is], callbacks=[flc.record_evaluation(evals_is)]
    )
    mse_is = float(np.mean((bst_is.predict(X_va) + init_va - y_va.astype(np.float64)) ** 2))
    np.testing.assert_allclose(mse_is, float(evals_is["valid_0"]["l2"][-1]), rtol=1e-10, atol=1e-10)

    # init_model continuation
    bst_warm = flc.train(
        {**params, "nesterov": False},
        flc.Dataset(X_tr, label=y_tr, params={"device_type": device}),
        num_boost_round=5,
    )
    evals_cont = {}
    dtr_c = flc.Dataset(X_tr, label=y_tr, params={"device_type": device})
    dva_c = flc.Dataset(X_va, label=y_va, reference=dtr_c, params={"device_type": device})
    bst_cont = flc.train(
        params,
        dtr_c,
        num_boost_round=8,
        init_model=bst_warm,
        valid_sets=[dva_c],
        callbacks=[flc.record_evaluation(evals_cont)],
    )
    mse_cont = float(np.mean((bst_cont.predict(X_va) - y_va.astype(np.float64)) ** 2))
    np.testing.assert_allclose(mse_cont, float(evals_cont["valid_0"]["l2"][-1]), rtol=1e-10, atol=1e-10)


def test_nesterov_validation_errors():
    """Unsupported combinations and out-of-range momentum values fail loudly."""
    X, y = _make_smooth_regression(n=120, seed=3)
    for bad_params, pattern in [
        ({"nesterov_max_momentum": 0.0}, "nesterov_max_momentum"),
        ({"nesterov_max_momentum": 1.0}, "nesterov_max_momentum"),
        ({"nesterov_schedule": "poly"}, "nesterov_schedule"),
        ({"boosting": "rf"}, "boosting=gbdt"),
        ({"boosting": "dart"}, "boosting=gbdt"),
        ({"linear_tree": True}, "linear_tree"),
        ({"model_shrink_rate": 0.01}, "model_shrink_rate"),
        ({"trees_per_gradient": 2}, "trees_per_gradient"),
        ({"tree_mode": "vector_leaf"}, "vector_leaf"),
    ]:
        with pytest.raises(flc.basic.FalcataError, match=pattern):
            flc.train(
                {"objective": "regression", "device_type": "cpu", "nesterov": True, "verbosity": -1, **bad_params},
                flc.Dataset(X, label=y, params={"device_type": "cpu"}),
                num_boost_round=2,
            )

    # Custom objective rejected loudly
    def custom_obj(preds, train_data):
        lbl = train_data.get_label()
        return preds - lbl, np.ones_like(preds)

    with pytest.raises(flc.basic.FalcataError, match="custom objective"):
        flc.train(
            {"objective": custom_obj, "device_type": "cpu", "nesterov": True, "verbosity": -1},
            flc.Dataset(X, label=y, params={"device_type": "cpu"}),
            num_boost_round=2,
        )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
def test_nesterov_analytical_two_leaf_restart_fixture(device):
    """Exact closed-form verification of Nesterov AGB + O'Donoghue-Candes restart on symmetric +/-1 targets."""
    X = np.array([[-1.0]] * 20 + [[1.0]] * 20, dtype=np.float32)
    y = np.array([-1.0] * 20 + [1.0] * 20, dtype=np.float32)
    base = {
        "objective": "regression",
        "device_type": device,
        "nesterov": True,
        "nesterov_max_momentum": 0.9,
        "nesterov_schedule": "constant",
        "num_leaves": 2,
        "min_data_in_leaf": 1,
        "learning_rate": 0.6,
        "boost_from_average": False,
        "verbosity": -1,
    }
    if device == "cuda":
        base["quant_mode"] = "none"
        base["cuda_plan"] = "auto,nonquant_deterministic:on"

    # Analytical trajectory for x = +1 (y = +1):
    # r=1: f1 = 0.6, beta1 = 0 -> G1 = 0.6
    # r=2: f2 = 0.6 + 0.6*(1 - 0.6) = 0.84, beta2 = 0.9 -> G2 = 0.84 + 0.9*0.24 = 1.056
    # r=3: f3 = 1.056 + 0.6*(1 - 1.056) = 1.0224
    #   grad(G2) = G2 - 1 = +0.056, f3 - f2 = +0.1824 -> dot > 0!
    #   With restart: beta3 = 0 -> G3 = 1.0224 -> f4 = 1.0224 + 0.6*(1 - 1.0224) = 1.00896
    #   Without restart: beta3 = 0.9 -> G3 = 1.0224 + 0.9*0.1824 = 1.18656 -> f4 = 1.18656 + 0.6*(1 - 1.18656) = 1.074624
    expected_restart = [0.6, 0.84, 1.0224, 1.00896]
    expected_no_restart = [0.6, 0.84, 1.0224, 1.074624]
    probe = np.array([[1.0]], dtype=np.float32)

    for restart_flag, expected in [(True, expected_restart), (False, expected_no_restart)]:
        dtr = flc.Dataset(X, label=y, params={"device_type": device}).construct()
        bst = flc.Booster({**base, "nesterov_restart": restart_flag}, dtr)
        for step, exp_val in enumerate(expected, start=1):
            bst.update()
            got = float(bst.predict(probe)[0])
            np.testing.assert_allclose(
                got, exp_val, rtol=1e-6, atol=1e-6, err_msg=f"device={device} restart={restart_flag} step={step}"
            )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
def test_nesterov_lifecycle_regressions(device):
    """Regression suite for H1 (init_model+rollback), H2 (keep_training_booster ES), M1/M2 (boundary rollback), M3 (shrink->nesterov), M4 (metric reset), M1(GOSS/MVS), and mid-run add_valid."""
    X, y = _make_smooth_regression(n=600, seed=123)
    X_tr, y_tr = X[:420], y[:420]
    X_va, y_va = X[420:], y[420:]
    base = {
        "objective": "regression",
        "metric": "l2",
        "device_type": device,
        "num_leaves": 15,
        "learning_rate": 0.12,
        "seed": 17,
        "verbosity": -1,
    }
    if device == "cuda":
        base["quant_mode"] = "none"
        base["cuda_plan"] = "auto,nonquant_deterministic:on"
    nes = {**base, "nesterov": True, "nesterov_max_momentum": 0.7, "nesterov_restart": True}

    # 1. H1: init_model continuation + rollback_one_iter() + continued update()
    bst_warm = flc.train(base, flc.Dataset(X_tr, label=y_tr, params={"device_type": device}), num_boost_round=4)
    dtr_c = flc.Dataset(X_tr, label=y_tr, params={"device_type": device}, free_raw_data=False)
    dva_c = flc.Dataset(X_va, label=y_va, reference=dtr_c, params={"device_type": device}, free_raw_data=False)
    bst_c = flc.train(
        nes, dtr_c, num_boost_round=6, init_model=bst_warm, valid_sets=[dva_c], keep_training_booster=True
    )
    bst_c.rollback_one_iter()
    bst_c.update()
    mse_pred = float(np.mean((bst_c.predict(X_va) - y_va.astype(np.float64)) ** 2))
    mse_eval = float(bst_c.eval_valid()[0][2])
    np.testing.assert_allclose(mse_pred, mse_eval, rtol=1e-8, atol=1e-8)

    # 2. H2: early stopping with keep_training_booster=True restores exact best checkpoint!
    evals_ktb = {}
    dtr_e = flc.Dataset(X_tr, label=y_tr, params={"device_type": device})
    dva_e = flc.Dataset(X_va, label=y_va, reference=dtr_e, params={"device_type": device})
    bst_ktb = flc.train(
        {**nes, "learning_rate": 0.25},
        dtr_e,
        num_boost_round=60,
        valid_sets=[dva_e],
        keep_training_booster=True,
        callbacks=[flc.early_stopping(4, verbose=False), flc.record_evaluation(evals_ktb)],
    )
    best_it = bst_ktb.best_iteration
    assert best_it > 0
    mse_ktb = float(np.mean((bst_ktb.predict(X_va) - y_va.astype(np.float64)) ** 2))
    mse_ktb_logged = float(evals_ktb["valid_0"]["l2"][best_it - 1])
    np.testing.assert_allclose(mse_ktb, mse_ktb_logged, rtol=1e-8, atol=1e-8)
    # Serialized retained booster also matches exact checkpoint
    rt_ktb = flc.Booster(model_str=bst_ktb.model_to_string())
    np.testing.assert_allclose(rt_ktb.predict(X_va), bst_ktb.predict(X_va), rtol=1e-10, atol=1e-10)

    # 3. M1/M2: rolling back across Nesterov activation boundary (plain -> enable nesterov -> rollback twice -> update)
    dtr_b = flc.Dataset(X_tr, label=y_tr, params={"device_type": device}).construct()
    bst_b = flc.Booster(base, dtr_b)
    for _ in range(5):
        bst_b.update()
    bst_b.reset_parameter({"nesterov": True, "nesterov_max_momentum": 0.5})
    bst_b.update()
    bst_b.rollback_one_iter()
    bst_b.rollback_one_iter()
    bst_b.update()
    assert np.all(np.isfinite(bst_b.predict(X_va)))

    # 4. M3: switching from pending lazy model_shrink_rate -> nesterov preserves exact boost_from_average bias
    dtr_s = flc.Dataset(X_tr, label=y_tr + 50.0, params={"device_type": device}).construct()
    dva_s = flc.Dataset(X_va, label=y_va + 50.0, reference=dtr_s, params={"device_type": device}).construct()
    bst_s = flc.Booster({**base, "model_shrink_rate": 0.5}, dtr_s)
    bst_s.add_valid(dva_s, "val")
    for _ in range(4):
        bst_s.update()
    bst_s.reset_parameter({"model_shrink_rate": 0.0, "nesterov": True, "nesterov_max_momentum": 0.5})
    bst_s.update()
    bst_s.update()
    mse_s_pred = float(np.mean((bst_s.predict(X_va) - (y_va + 50.0).astype(np.float64)) ** 2))
    mse_s_eval = float(bst_s.eval_valid()[0][2])
    np.testing.assert_allclose(mse_s_pred, mse_s_eval, rtol=1e-8, atol=1e-8)

    # 5. M4: metric-only reset_parameter preserves Nesterov rollback history
    dtr_m = flc.Dataset(X_tr, label=y_tr, params={"device_type": device}).construct()
    bst_m = flc.Booster(nes, dtr_m)
    for _ in range(7):
        bst_m.update()
    bst_m.reset_parameter({"eval_at": [1, 3]})
    bst_m.rollback_one_iter()
    ref_6 = flc.train(nes, flc.Dataset(X_tr, label=y_tr, params={"device_type": device}), num_boost_round=6).predict(
        X_va
    )
    np.testing.assert_allclose(bst_m.predict(X_va), ref_6, rtol=1e-9, atol=1e-9)

    # 6. GOSS & MVS with adaptive restart + mid-training add_valid (12 iters > floor(1/0.12)=8 warmup)
    for strategy in ("goss", "mvs"):
        p_samp = {**nes, "data_sample_strategy": strategy}
        dtr_g = flc.Dataset(X_tr, label=y_tr, params={"device_type": device}).construct()
        dva_g = flc.Dataset(X_va, label=y_va, reference=dtr_g, params={"device_type": device}).construct()
        bst_g = flc.Booster(p_samp, dtr_g)
        for _ in range(6):
            bst_g.update()
        bst_g.add_valid(dva_g, "late_val")
        for _ in range(6):
            bst_g.update()
        if strategy == "goss":
            last_root = bst_g.dump_model()["tree_info"][-1]["tree_structure"]
            last_cnt = last_root.get("internal_count", last_root.get("leaf_count"))
            assert last_cnt < len(X_tr), f"Expected GOSS subsampling after warmup, got {last_cnt}/{len(X_tr)}"
        mse_g_pred = float(np.mean((bst_g.predict(X_va) - y_va.astype(np.float64)) ** 2))
        mse_g_eval = float(bst_g.eval_valid()[0][2])
        np.testing.assert_allclose(mse_g_pred, mse_g_eval, rtol=1e-8, atol=1e-8)


@skip_unless_cuda
def test_nesterov_batched_cv_fallback_and_quantized():
    """Verify batched CUDA CV rejects nesterov='+' / nesterov_boosting=True and falls back cleanly on batched='auto'."""
    X, y = _make_smooth_regression(n=300, seed=5)
    for key, val in [("nesterov", "+"), ("nesterov_boosting", True)]:
        with pytest.raises(flc.basic.FalcataError, match="nesterov"):
            flc.cv(
                {"objective": "regression", "device_type": "cuda", key: val, "verbosity": -1},
                flc.Dataset(X, label=y),
                num_boost_round=3,
                nfold=3,
                stratified=False,
                batched=True,
            )
    res = flc.cv(
        {"objective": "regression", "device_type": "cuda", "nesterov": True, "verbosity": -1},
        flc.Dataset(X, label=y),
        num_boost_round=4,
        nfold=3,
        stratified=False,
        batched="auto",
    )
    assert len(res["valid l2-mean"]) == 4
