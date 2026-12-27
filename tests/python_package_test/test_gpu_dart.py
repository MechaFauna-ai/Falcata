# coding: utf-8
"""Tests for GPU-Native Fast DART (cached leaf-ID score updates, CUDA metrics, and #821 Batched Ensembles)."""

import os

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA-only test")


def _make_binary(n=3000, p=16, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    logits = 1.2 * X[:, 0] - 1.0 * X[:, 1] + 0.8 * X[:, 2] * X[:, 3] - 0.6 * np.abs(X[:, 4]) + 0.5 * X[:, 5]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=n) < probs).astype(np.float32)
    return X, y


def _make_regression(n=2500, p=12, seed=19):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (
        2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.9 * X[:, 2] * X[:, 3] + 0.5 * np.sin(X[:, 4]) + rng.normal(scale=0.35, size=n)
    ).astype(np.float32)
    return X, y


@pytest.mark.parametrize("xgboost_dart_mode", [False, True])
@pytest.mark.parametrize("uniform_drop", [False, True])
def test_gpu_dart_exact_parity_with_cpu_dart(xgboost_dart_mode, uniform_drop):
    X, y = _make_regression(n=2200, p=10, seed=7)
    X_tr, y_tr = X[:1600], y[:1600]
    X_val, y_val = X[1600:1900], y[1600:1900]
    X_te = X[1900:]

    base = {
        "objective": "regression",
        "boosting_type": "dart",
        "drop_rate": 0.15,
        "max_drop": 10,
        "skip_drop": 0.2,
        "uniform_drop": uniform_drop,
        "xgboost_dart_mode": xgboost_dart_mode,
        "drop_seed": 13,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "min_data_in_leaf": 15,
        "lambda_l2": 1.0,
        "quant_mode": "none",
        "cuda_precision": "fp64",
        "verbose": -1,
        "seed": 42,
    }
    evals_cpu = {}
    dtr_c = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cpu"})
    dva_c = flc.Dataset(X_val, label=y_val, reference=dtr_c, params={"device_type": "cpu"})
    m_cpu = flc.train(
        {**base, "device_type": "cpu", "metric": "rmse"},
        dtr_c,
        num_boost_round=30,
        valid_sets=[dva_c],
        callbacks=[flc.record_evaluation(evals_cpu)],
    )

    evals_gpu = {}
    dtr_g = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda"})
    dva_g = flc.Dataset(X_val, label=y_val, reference=dtr_g, params={"device_type": "cuda"})
    m_gpu = flc.train(
        {**base, "device_type": "cuda", "metric": "rmse"},
        dtr_g,
        num_boost_round=30,
        valid_sets=[dva_g],
        callbacks=[flc.record_evaluation(evals_gpu)],
    )

    p_cpu = m_cpu.predict(X_te)
    p_gpu = m_gpu.predict(X_te)
    np.testing.assert_allclose(p_gpu, p_cpu, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(evals_gpu["valid_0"]["rmse"], evals_cpu["valid_0"]["rmse"], rtol=1e-7, atol=1e-7)


def test_gpu_dart_bagged_binary_and_multiclass():
    X, y = _make_binary(n=2400, p=12, seed=55)
    X_tr, y_tr = X[:1800], y[:1800]
    X_te, y_te = X[1800:], y[1800:]

    m_bin = flc.train(
        {
            "objective": "binary",
            "boosting_type": "dart",
            "device_type": "cuda",
            "drop_rate": 0.1,
            "max_drop": 15,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "num_leaves": 31,
            "learning_rate": 0.1,
            "verbose": -1,
            "seed": 42,
        },
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=40,
    )
    p = m_bin.predict(X_te)
    assert np.all(np.isfinite(p))
    assert float(np.mean((p >= 0.5) == y_te)) > 0.72

    # Multiclass GPU DART
    y_mc = np.clip((X[:, 0] + X[:, 1] > 0.5).astype(int) + (X[:, 2] > 0.0).astype(int), 0, 2)
    m_mc = flc.train(
        {
            "objective": "multiclass",
            "num_class": 3,
            "boosting_type": "dart",
            "device_type": "cuda",
            "drop_rate": 0.12,
            "max_drop": 10,
            "num_leaves": 15,
            "learning_rate": 0.1,
            "verbose": -1,
            "seed": 42,
        },
        flc.Dataset(X[:1800], label=y_mc[:1800]),
        num_boost_round=25,
    )
    p_mc = m_mc.predict(X[1800:])
    assert p_mc.shape == (600, 3)
    assert np.all(np.isfinite(p_mc))
    assert float(np.mean(np.argmax(p_mc, axis=1) == y_mc[1800:])) > 0.75


def test_gpu_dart_in_heterogeneous_batched_ensemble_and_standalone_parity():
    X, y = _make_regression(n=2000, p=10, seed=88)
    X_tr, y_tr = X[:1500], y[:1500]
    X_te, y_te = X[1500:], y[1500:]
    dtrain = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "min_data_in_leaf": 15}).construct()

    base = {
        "objective": "regression",
        "device_type": "cuda",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "min_data_in_leaf": 15,
        "lambda_l2": 1.0,
        "quant_mode": "fixedpoint",
        "drop_rate": 0.15,
        "max_drop": 10,
        "drop_seed": 21,
        "verbose": -1,
    }
    # 1. Exact parity between Ensemble(boosting_type='dart') and standalone flc.train(boosting_type='dart')
    ens_dart = flc.Ensemble(
        params={**base, "boosting_type": "dart", "seed": 42},
        members=flc.Bags(k=1, rows=None, base_seed=42),
    )
    ens_dart.fit(dtrain, num_boost_round=30)
    m_standalone = flc.train(
        {**base, "boosting_type": "dart", "seed": 42},
        flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "min_data_in_leaf": 15}).construct(),
        num_boost_round=30,
    )
    np.testing.assert_allclose(ens_dart.predict(X_te), m_standalone.predict(X_te), rtol=1e-7, atol=1e-7)

    # 2. Heterogeneous GBDT + DART ensemble in one batched GPU fit!
    ens_het = flc.Ensemble(
        params=base,
        members=flc.Bags(k=4, rows=flc.Subsample(0.85), base_seed=17),
        overrides={"boosting_type": ["gbdt", "dart", "gbdt", "dart"], "drop_seed": [11, 13, 17, 19]},
    )
    ens_het.fit(dtrain, num_boost_round=35)
    assert len(ens_het.boosters_) == 4
    p_gbdt = ens_het.boosters_[0].predict(X_te)
    p_dart = ens_het.boosters_[1].predict(X_te)
    p_ens = ens_het.predict(X_te)
    assert np.all(np.isfinite(p_ens))
    assert float(np.corrcoef(p_gbdt, p_dart)[0, 1]) < 0.995
    rmse_ens = float(np.sqrt(np.mean((p_ens - y_te) ** 2)))
    assert rmse_ens < float(np.std(y_te)) * 0.55


def test_cuda_dart_reset_training_data_keeps_valid_caches_aligned():
    """Resetting training data on a CUDA DART booster with validation data must keep caches aligned."""
    rng = np.random.default_rng(202)
    X1 = rng.standard_normal((400, 6)).astype(np.float32)
    y1 = (X1[:, 0] - 0.5 * X1[:, 1] + 0.1 * rng.standard_normal(400)).astype(np.float32)
    X_v1 = rng.standard_normal((120, 6)).astype(np.float32)
    y_v1 = (X_v1[:, 0] - 0.5 * X_v1[:, 1]).astype(np.float32)
    X_v2 = rng.standard_normal((250, 6)).astype(np.float32)
    y_v2 = (X_v2[:, 0] - 0.5 * X_v2[:, 1]).astype(np.float32)

    params = {
        "device": "cuda",
        "boosting": "dart",
        "objective": "regression",
        "num_leaves": 8,
        "learning_rate": 0.1,
        "drop_rate": 0.2,
        "drop_seed": 7,
        "verbosity": -1,
    }
    dtrain1 = flc.Dataset(X1, label=y1).construct()
    dval1 = flc.Dataset(X_v1, label=y_v1, reference=dtrain1).construct()
    bst = flc.Booster(params, dtrain1)
    bst.add_valid(dval1, "val1")
    for _ in range(4):
        bst.update()

    # Reset training data (preserving val1), then add a differently sized val2 and keep training.
    dtrain2 = flc.Dataset(X1[:300], label=y1[:300], reference=dtrain1).construct()
    bst.update(train_set=dtrain2)
    dval2 = flc.Dataset(X_v2, label=y_v2, reference=dtrain2).construct()
    bst.add_valid(dval2, "val2")
    for _ in range(5):
        bst.update()
    ev = bst.eval_valid()
    assert len(ev) == 2
    assert all(np.isfinite(item[2]) for item in ev)


def test_cuda_dart_ensemble_early_stopping_preserves_best_iteration_weights():
    """DART fold-based early stopping must restore best-iteration tree weights matching saved OOF."""
    rng = np.random.default_rng(303)
    n = 1200
    X = rng.standard_normal((n, 8)).astype(np.float32)
    y = (1.5 * X[:, 0] - 1.2 * X[:, 1] + 2.0 * rng.standard_normal(n)).astype(np.float32)
    fold_ids = (np.arange(n) % 3).astype(np.uint8)

    ens = flc.Ensemble(
        {
            "device": "cuda",
            "boosting": "dart",
            "objective": "regression",
            "num_leaves": 31,
            "learning_rate": 0.25,
            "drop_rate": 0.2,
            "drop_seed": 11,
            "quant_mode": "none",
            "verbosity": -1,
        },
        members=flc.Bags(k=3, base_seed=42),
        num_boost_round=40,
    ).fit(X, y, fold_ids=fold_ids, early_stopping_rounds=4, return_oof=True)

    assert ens.oof_predictions_ is not None
    # Each fold booster's predictions on its held-out fold must match the saved best-iteration OOF.
    for f in range(3):
        val_mask = fold_ids == f
        p_fold = ens.boosters_[f].predict(X[val_mask])
        np.testing.assert_allclose(p_fold, ens.oof_predictions_[val_mask], rtol=1e-4, atol=1e-4)


def test_gpu_dart_ensemble_constant_trees_keep_cum_scale_aligned():
    """Interspersed constant trees (stumps) under DART must keep dart_cum_scale aligned with trees."""
    rng = np.random.default_rng(123)
    n = 200
    X = rng.normal(size=(n, 4)).astype(np.float32)
    y = (0.3 * X[:, 0] + rng.normal(scale=1.0, size=n)).astype(np.float32)
    fold_ids = (np.arange(n) % 2).astype(np.uint8)

    # Dynamic bagging + high min_gain_to_split produces interspersed constant trees alongside normal trees.
    ens = flc.Ensemble(
        params={
            "device": "cuda",
            "boosting": "dart",
            "objective": "regression",
            "num_leaves": 7,
            "min_data_in_leaf": 20,
            "min_gain_to_split": 2.0,
            "bagging_fraction": 0.6,
            "bagging_freq": 1,
            "learning_rate": 0.2,
            "drop_rate": 0.35,
            "skip_drop": 0.0,
            "drop_seed": 7,
            "quant_mode": "none",
            "verbosity": -1,
        },
        members=flc.Bags(k=2, base_seed=5),
        num_boost_round=25,
    ).fit(X, y, fold_ids=fold_ids, early_stopping_rounds=5, return_oof=True)

    assert ens.oof_predictions_ is not None
    assert np.all(np.isfinite(ens.oof_predictions_))
    for f in range(2):
        val_mask = fold_ids == f
        p_fold = ens.boosters_[f].predict(X[val_mask])
        np.testing.assert_allclose(p_fold, ens.oof_predictions_[val_mask], rtol=1e-4, atol=1e-4)


def test_gpu_dart_rollback_invalidates_leaf_cache():
    """Rolling back a DART iteration and continuing with a constant tree must not read stale cached leaf IDs."""
    rng = np.random.default_rng(555)
    X = rng.normal(size=(300, 6)).astype(np.float32)
    y = (1.5 * X[:, 0] - X[:, 1] + rng.normal(scale=0.3, size=300)).astype(np.float32)
    dtrain = flc.Dataset(X, label=y, params={"device_type": "cuda"}).construct()
    booster = flc.Booster(
        params={
            "device_type": "cuda",
            "boosting_type": "dart",
            "objective": "regression",
            "num_leaves": 15,
            "min_data_in_leaf": 10,
            "learning_rate": 0.1,
            "drop_rate": 0.5,
            "skip_drop": 0.0,
            "drop_seed": 3,
            "quant_mode": "none",
            "verbose": -1,
        },
        train_set=dtrain,
    )
    for _ in range(5):
        booster.update()
    booster.rollback_one_iter()
    # Force a stump on the next iteration at the rolled-back slot, then continue training and dropping.
    booster.reset_parameter({"min_gain_to_split": 1e9})
    booster.update()
    booster.reset_parameter({"min_gain_to_split": 0.0})
    for _ in range(5):
        booster.update()
    preds = booster.predict(X)
    assert np.all(np.isfinite(preds))
