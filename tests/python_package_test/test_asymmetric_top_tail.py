# coding: utf-8
"""Tests for PR 18: Asymmetric Top-Tail (ASL) & LDAM positive-margin binary objectives + Platt-aligned pr_auc_blend."""

import os
import tempfile

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, log_loss

import falcata as flc

HAS_CUDA = os.environ.get("TASK", "") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _make_imbalanced(seed: int = 42, n: int = 1200, pos_bias: float = -3.2):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 10)).astype(np.float32)
    z = 1.8 * X[:, 0] - 1.5 * X[:, 1] + 0.9 * X[:, 2] * X[:, 3] + pos_bias
    p = 1.0 / (1.0 + np.exp(-z))
    y = (rng.random(n) < p).astype(np.float32)
    return X, y


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "extra",
    [
        {"asl_gamma_neg": 2.0},
        {"binary_pos_margin": 1.5},
        {"asl_gamma_neg": 1.5, "binary_pos_margin": 1.0},
        {"focal_gamma": 1.0, "asl_gamma_neg": 3.0},
    ],
)
def test_asl_and_ldam_standalone_train_and_serialize(device, extra):
    X, y = _make_imbalanced(seed=101, n=900)
    X_tr, y_tr = X[:700], y[:700]
    X_te, y_te = X[700:], y[700:]
    params = {
        "objective": "binary",
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.08,
        "device_type": device,
        "verbose": -1,
        "seed": 7,
        **extra,
    }
    dtr = flc.Dataset(X_tr, label=y_tr)
    bst = flc.train(params, dtr, num_boost_round=40)
    probs = bst.predict(X_te)
    assert np.all(np.isfinite(probs))
    assert np.all((probs > 0.0) & (probs < 1.0))
    assert average_precision_score(y_te, probs) > 0.40

    # Serializes as standard binary model (.txt and .falb) with exact prediction parity
    with tempfile.TemporaryDirectory() as tmp:
        p_txt = os.path.join(tmp, "m.txt")
        p_falb = os.path.join(tmp, "m.falb")
        bst.save_model(p_txt)
        bst.save_model(p_falb)
        np.testing.assert_allclose(flc.Booster(model_file=p_txt).predict(X_te), probs, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(flc.Booster(model_file=p_falb).predict(X_te), probs, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA")
@pytest.mark.parametrize(
    "extra",
    [
        {"asl_gamma_neg": 2.0},
        {"binary_pos_margin": 1.5},
        {"asl_gamma_neg": 2.0, "binary_pos_margin": 1.0},
    ],
)
def test_asl_and_ldam_cpu_cuda_numerical_parity(extra):
    X, y = _make_imbalanced(seed=202, n=600)
    base = {
        "objective": "binary",
        "max_depth": 3,
        "num_leaves": 7,
        "learning_rate": 0.05,
        "min_data_in_leaf": 15,
        "lambda_l2": 2.0,
        "verbose": -1,
        "seed": 13,
        **extra,
    }
    b_cpu = flc.train({**base, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=15)
    b_gpu = flc.train(
        {**base, "device_type": "cuda", "quant_mode": "none"}, flc.Dataset(X, label=y), num_boost_round=15
    )
    p_cpu = b_cpu.predict(X[:50], raw_score=True)
    p_gpu = b_gpu.predict(X[:50], raw_score=True)
    np.testing.assert_allclose(p_cpu, p_gpu, rtol=1e-3, atol=1e-3)


def test_asl_and_ldam_reset_parameter_and_validation():
    X, y = _make_imbalanced(seed=303, n=400)
    for bad in [
        {"asl_gamma_neg": -1.0},
        {"asl_gamma_neg": 51.0},
        {"asl_gamma_neg": float("inf")},
        {"asl_gamma_neg": float("nan")},
        {"binary_pos_margin": -0.5},
        {"binary_pos_margin": 51.0},
        {"binary_pos_margin": float("inf")},
        {"binary_pos_margin": float("nan")},
    ]:
        with pytest.raises(flc.basic.FalcataError, match="asl_gamma_neg|binary_pos_margin|Check failed"):
            flc.train({"objective": "binary", "verbose": -1, **bad}, flc.Dataset(X, label=y), num_boost_round=5)

    # Verify reset_parameter genuinely changes subsequent gradients (resetting back to 0 diverges from keeping 2.0)
    bst_reset = flc.train(
        {"objective": "binary", "asl_gamma_neg": 2.0, "max_depth": 3, "verbose": -1, "seed": 7},
        flc.Dataset(X, label=y),
        num_boost_round=5,
        keep_training_booster=True,
    )
    bst_keep = flc.train(
        {"objective": "binary", "asl_gamma_neg": 2.0, "max_depth": 3, "verbose": -1, "seed": 7},
        flc.Dataset(X, label=y),
        num_boost_round=5,
        keep_training_booster=True,
    )
    bst_reset.reset_parameter({"asl_gamma_neg": 0.0, "binary_pos_margin": 0.0})
    for _ in range(5):
        bst_reset.update()
        bst_keep.update()
    p_reset = bst_reset.predict(X[:20], raw_score=True)
    p_keep = bst_keep.predict(X[:20], raw_score=True)
    assert np.all(np.isfinite(p_reset))
    assert float(np.max(np.abs(p_reset - p_keep))) > 1e-3


def test_ldam_exact_init_score_large_margin_and_multiclassova():
    """Balanced classes + unit sigmoid + pure LDAM margin m has exact init_score == m / 2 even at m=45."""
    rng = np.random.default_rng(606)
    X = np.zeros((200, 2), dtype=np.float32)  # constant features -> 0 splits, raw score == exact init_score
    y = np.array([0.0] * 100 + [1.0] * 100, dtype=np.float32)
    for margin in (1.5, 20.0, 45.0):
        bst = flc.train(
            {
                "objective": "binary",
                "binary_pos_margin": margin,
                "sigmoid": 1.0,
                "min_data_in_leaf": 200,
                "verbose": -1,
            },
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
        raw0 = float(bst.predict(X[:1], raw_score=True)[0])
        assert abs(raw0 - 0.5 * margin) < 1e-6, f"margin={margin}: got {raw0}, expected {0.5 * margin}"

    # Verify multiclassova works cleanly on CPU (and CUDA when available) with ASL/LDAM
    X_mc = rng.normal(size=(300, 6)).astype(np.float32)
    y_mc = np.argmax(np.column_stack([X_mc[:, 0], X_mc[:, 1], -X_mc[:, 0] - X_mc[:, 1]]), axis=1).astype(np.float32)
    for dev in DEVICES:
        bst_ova = flc.train(
            {
                "objective": "multiclassova",
                "num_class": 3,
                "asl_gamma_neg": 2.0,
                "binary_pos_margin": 1.0,
                "max_depth": 3,
                "device_type": dev,
                "verbose": -1,
            },
            flc.Dataset(X_mc, label=y_mc),
            num_boost_round=10,
        )
        preds = bst_ova.predict(X_mc[:15])
        assert preds.shape == (15, 3)
        assert np.all(np.isfinite(preds))
        assert np.all((preds > 0.0) & (preds < 1.0))


@pytest.mark.parametrize("device", DEVICES)
def test_batched_diverse_ensemble_asl_ldam_and_platt_aligned_pr_auc_blend(device):
    X, y = _make_imbalanced(seed=404, n=1000)
    X_tr, y_tr = X[:800], y[:800]
    X_te, y_te = X[800:], y[800:]

    specs = [
        flc.ModelSpec("gbdt_std", {"max_depth": 5, "num_leaves": 31, "learning_rate": 0.05}),
        flc.ModelSpec("gbdt_asl_neg2", {"max_depth": 5, "num_leaves": 31, "learning_rate": 0.05, "asl_gamma_neg": 2.0}),
        flc.ModelSpec("gbdt_ldam", {"max_depth": 5, "num_leaves": 31, "learning_rate": 0.05, "binary_pos_margin": 1.5}),
        flc.ModelSpec(
            "gbdt_rus", {"max_depth": 5, "num_leaves": 31, "learning_rate": 0.05}, rows=flc.BalancedRUS(ratio="auto")
        ),
    ]
    ens = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        nfold=4,
        num_boost_round=45,
        early_stopping_rounds=12,
        selector="pr_auc_blend",
        include_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        device_type=device,
        seed=42,
    ).fit(X_tr, y_tr)

    imbs = {st["name"]: st["imbalance"] for st in ens.family_stats_}
    assert "asl(gamma_neg=2)" in imbs["gbdt_asl_neg2"]
    assert "ldam(margin=1.5)" in imbs["gbdt_ldam"]

    # Single flat Booster export parity
    bst = ens.to_booster()
    p_ens = ens.predict(X_te)
    p_bst = bst.predict(X_te)
    np.testing.assert_allclose(p_ens, p_bst, rtol=1e-5, atol=1e-5)
    assert average_precision_score(y_te, p_ens) > 0.40


def test_platt_aligned_caruana_handles_mismatched_family_scales():
    """Verify centered/scaled per-family Platt alignment handles large shifts (+8, +20, +50) cleanly."""
    rng = np.random.default_rng(505)
    n = 2000
    s1 = rng.normal(size=n)
    s2 = rng.normal(size=n)
    true_logit = 1.5 * s1 + 1.5 * s2 - 3.0
    y = (rng.random(n) < (1.0 / (1.0 + np.exp(-true_logit)))).astype(np.float64)
    f0 = 1.5 * s1 - 3.0
    fids = np.arange(n, dtype=np.uint8) % 5

    for shift in (8.0, 20.0, 50.0):
        f1 = 0.05 * (1.5 * s2) + shift
        oof = np.column_stack([f0, f1])
        ap_f0 = average_precision_score(y, f0)
        ap_f1 = average_precision_score(y, f1)

        res = flc.select_ensemble_weights(oof, y, task="binary", method="caruana_pr_auc_calibrated", fold_ids=fids)
        assert res.weights[0] > 0.0
        assert res.weights[1] > 0.0
        comb = oof @ res.weights + res.intercept
        ap_comb = average_precision_score(y, comb)
        p_comb = 1.0 / (1.0 + np.exp(-np.clip(comb, -35.0, 35.0)))
        ll_comb = float(log_loss(y, p_comb))
        assert ap_comb > max(ap_f0, ap_f1) + 0.05
        assert ll_comb < 0.28, f"shift={shift}: poorly calibrated logloss={ll_comb}"

        res_blend = flc.select_ensemble_weights(oof, y, task="binary", method="pr_auc_blend", fold_ids=fids)
        comb_b = oof @ res_blend.weights + res_blend.intercept
        assert average_precision_score(y, comb_b) > max(ap_f0, ap_f1) + 0.05

    # Explicitly test fit_intercept=False produces strictly zero intercept and finite positive weights
    oof_zero = np.column_stack([f0, 0.05 * (1.5 * s2)])
    res_noint = flc.select_ensemble_weights(
        oof_zero, y, task="binary", method="pr_auc_blend", fold_ids=fids, fit_intercept=False
    )
    assert res_noint.intercept == 0.0
    assert np.all(np.isfinite(res_noint.weights))
    assert np.all(res_noint.weights >= 0.0)
