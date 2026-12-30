# coding: utf-8
"""CPU unit, analytical, lifecycle, and validation tests for MVS and SGLB (#914)."""

import numpy as np
import pytest

import falcata as flc


def test_model_shrink_cpu_analytical_rollback_and_early_stopping():
    """Verify exact analytical schedule, RollbackOneIter, and early-stopping checkpoint recovery."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(400, 4)).astype(np.float32)
    X[:200, 0] = -2.0
    X[200:, 0] = 2.0
    y = np.concatenate([-np.ones(200), np.ones(200)]).astype(np.float32)

    # Constant mode: lr=0.5, msr=0.5 -> c = 0.75
    # Iter 0: F_0 = 0.5*y; Iter 1: F_1 = (0.375 + 0.3125)*y = 0.6875*y
    d = flc.Dataset(X, y, free_raw_data=False).construct()
    bst = flc.Booster(
        {
            "device_type": "cpu",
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

    # Rollback must undo the shrink factor and restore exact F_0 = 0.5*y!
    bst.rollback_one_iter()
    np.testing.assert_allclose(bst.predict(X), 0.5 * y, atol=1e-5)
    # Re-applying update must reproduce 0.6875*y identically!
    bst.update()
    np.testing.assert_allclose(bst.predict(X), 0.6875 * y, atol=1e-5)

    # Python early stopping via Clone(0, best_iteration) must recover exact best checkpoint!
    X_tr = rng.normal(size=(300, 4)).astype(np.float32)
    y_tr = (100.0 + 2.0 * X_tr[:, 0] + rng.normal(0, 0.2, size=300)).astype(np.float32)
    # Opposite-sign validation labels ensure iteration 1 is optimal and early stopping triggers cleanly.
    X_va = rng.normal(size=(150, 4)).astype(np.float32)
    y_va = (100.0 - 2.0 * X_va[:, 0]).astype(np.float32)
    params = {
        "device_type": "cpu",
        "objective": "regression",
        "boost_from_average": True,
        "num_leaves": 7,
        "learning_rate": 0.2,
        "model_shrink_rate": 0.2,
        "model_shrink_mode": "constant",
        "verbose": -1,
    }
    m_1 = flc.train(params, flc.Dataset(X_tr, y_tr), num_boost_round=1)
    d_tr = flc.Dataset(X_tr, y_tr)
    d_va = flc.Dataset(X_va, y_va, reference=d_tr)
    m_es = flc.train(
        params,
        d_tr,
        num_boost_round=20,
        valid_sets=[d_va],
        callbacks=[flc.early_stopping(stopping_rounds=4, verbose=False)],
    )
    assert m_es.best_iteration == 1
    np.testing.assert_allclose(m_es.predict(X_va), m_1.predict(X_va), atol=1e-5)


def test_mvs_cpu_heavy_tail_and_empty_draw_safety():
    """Verify log-spaced MVS handles 1e10 dynamic range and empty-draw fallback preserves valid index layout."""
    # 1. Heavy-tailed targets (1e6 outlier + 1.0 + 98 tiny residuals) with mvs_reg=0, f=0.5.
    X = np.arange(100, dtype=np.float32).reshape(-1, 1)
    y = np.full(100, 1e-4, dtype=np.float32)
    y[0] = 1e6
    y[1] = 1.0
    m = flc.train(
        {
            "device_type": "cpu",
            "objective": "regression",
            "boost_from_average": False,
            "data_sample_strategy": "mvs",
            "bagging_fraction": 0.5,
            "mvs_reg": 0.0,
            "num_leaves": 7,
            "min_data_in_leaf": 2,
            "learning_rate": 0.1,
            "verbose": -1,
        },
        flc.Dataset(X, y),
        num_boost_round=10,
    )
    assert np.all(np.isfinite(m.predict(X)))

    # 2. Small 4-row table with bagging_fraction=0.1 and bagging_seed=7 (empty draw trigger).
    X4 = np.arange(4, dtype=np.float32).reshape(-1, 1)
    y4 = np.zeros(4, dtype=np.float32)
    m4 = flc.train(
        {
            "device_type": "cpu",
            "objective": "regression",
            "data_sample_strategy": "mvs",
            "bagging_fraction": 0.1,
            "bagging_seed": 7,
            "min_data_in_leaf": 1,
            "num_leaves": 4,
            "verbose": -1,
        },
        flc.Dataset(X4, y4),
        num_boost_round=5,
    )
    np.testing.assert_allclose(m4.predict(X4), 0.0, atol=1e-12)


def test_langevin_cpu_zero_weight_rows_unaffected():
    """Zero-weight rows must receive zero Langevin noise and never influence split selection."""
    rng = np.random.default_rng(404)
    X = rng.normal(size=(200, 4)).astype(np.float32)
    y = (2.0 * X[:, 0] + rng.normal(0, 0.1, size=200)).astype(np.float32)
    # Add 200 zero-weight decoy rows with extreme feature values.
    X_decoy = np.full((200, 4), 100.0, dtype=np.float32)
    y_decoy = np.full(200, -100.0, dtype=np.float32)
    X_all = np.vstack([X, X_decoy])
    y_all = np.concatenate([y, y_decoy])
    w_all = np.concatenate([np.ones(200, dtype=np.float32), np.zeros(200, dtype=np.float32)])

    m = flc.train(
        {
            "device_type": "cpu",
            "objective": "regression",
            "langevin": True,
            "diffusion_temperature": 50.0,
            "num_leaves": 7,
            "learning_rate": 0.1,
            "seed": 1,
            "verbose": -1,
        },
        flc.Dataset(X_all, y_all, weight=w_all),
        num_boost_round=10,
    )
    preds = m.predict(X)
    assert np.all(np.isfinite(preds))
    assert float(np.sqrt(np.mean((preds - y) ** 2))) < 1.5


def test_mvs_and_sglb_cpu_validation_guards():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4)).astype(np.float32)
    y = rng.normal(size=200).astype(np.float32)

    with pytest.raises(flc.basic.FalcataError, match="does not support data_sample_strategy=mvs"):
        flc.train(
            {
                "device_type": "cpu",
                "boosting": "rf",
                "data_sample_strategy": "mvs",
                "bagging_fraction": 0.5,
                "verbose": -1,
            },
            flc.Dataset(X, y),
            2,
        )
    with pytest.raises(flc.basic.FalcataError, match="leaf-renewal"):
        flc.train(
            {
                "device_type": "cpu",
                "objective": "regression_l1",
                "data_sample_strategy": "mvs",
                "bagging_fraction": 0.5,
                "verbose": -1,
            },
            flc.Dataset(X, y),
            2,
        )
    with pytest.raises(flc.basic.FalcataError, match="learning_rate \\* model_shrink_rate"):
        flc.train(
            {"device_type": "cpu", "learning_rate": 0.5, "model_shrink_rate": 2.0, "verbose": -1}, flc.Dataset(X, y), 2
        )
    with pytest.raises(flc.basic.FalcataError, match="model_shrink_rate must be < 1.0"):
        flc.train(
            {"device_type": "cpu", "model_shrink_mode": "decreasing", "model_shrink_rate": 1.0, "verbose": -1},
            flc.Dataset(X, y),
            2,
        )
    with pytest.raises(flc.basic.FalcataError, match="init_score"):
        flc.train(
            {"device_type": "cpu", "model_shrink_rate": 0.1, "verbose": -1},
            flc.Dataset(X, y, init_score=np.ones(200, dtype=np.float64)),
            1,
        )
    # Validation init_score also rejected up front
    d_tr = flc.Dataset(X[:150], y[:150])
    d_va = flc.Dataset(X[150:], y[150:], reference=d_tr, init_score=np.ones(50, dtype=np.float64))
    with pytest.raises(flc.basic.FalcataError, match="validation init_score"):
        flc.train({"device_type": "cpu", "model_shrink_rate": 0.1, "verbose": -1}, d_tr, 2, valid_sets=[d_va])
    # Custom objective rejected with model_shrink_rate
    with pytest.raises(flc.basic.FalcataError, match="custom objectives"):
        flc.train(
            {
                "device_type": "cpu",
                "objective": lambda p, d: (p - d.get_label(), np.ones_like(p)),
                "model_shrink_rate": 0.1,
                "verbose": -1,
            },
            flc.Dataset(X, y),
            2,
        )
    # Langevin rejected with RF and DART
    for b in ("rf", "dart"):
        with pytest.raises(flc.basic.FalcataError, match=f"langevin=true is not supported with boosting={b}"):
            flc.train(
                {
                    "device_type": "cpu",
                    "boosting": b,
                    "bagging_freq": 1,
                    "bagging_fraction": 0.8,
                    "langevin": True,
                    "verbose": -1,
                },
                flc.Dataset(X, y),
                2,
            )
    # MVS, Langevin, and model_shrink_rate are all supported with num_gpu > 1
    m = flc.train(
        {"device_type": "cpu", "num_gpu": 2, "data_sample_strategy": "mvs", "bagging_fraction": 0.5, "verbose": -1},
        flc.Dataset(X, y),
        2,
    )
    assert np.all(np.isfinite(m.predict(X)))


@pytest.mark.parametrize("bagging_fraction", [0.5, 0.8])
def test_mvs_on_sparse_columns(bagging_fraction):
    """The rows MVS leaves out must come in ascending order, or sparse columns give them the wrong leaf."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 8)) * (rng.random((5000, 8)) < 0.1)
    y = X @ rng.normal(size=8) + 0.1 * rng.normal(size=5000)
    predictions = []
    for extra in ({"is_enable_sparse": True}, {"is_enable_sparse": False}, {"num_threads": 4}):
        params = {
            "objective": "regression",
            "metric": "l2",
            "data_sample_strategy": "mvs",
            "bagging_fraction": bagging_fraction,
            "bagging_freq": 1,
            "deterministic": True,
            "num_threads": 1,
            "device_type": "cpu",
            "verbosity": -1,
            **extra,
        }
        data = flc.Dataset(X, y, free_raw_data=False)
        history = {}
        model = flc.train(params, data, 50, valid_sets=[data], callbacks=[flc.record_evaluation(history)])
        prediction = model.predict(X)
        # the scores kept while training are those of the model
        np.testing.assert_allclose(history["training"]["l2"][-1], np.mean((prediction - y) ** 2), rtol=1e-6)
        predictions.append(prediction)
    np.testing.assert_allclose(predictions[1], predictions[0], rtol=1e-9)
    np.testing.assert_allclose(predictions[2], predictions[0], rtol=1e-9)


def test_mvs_does_not_depend_on_num_threads():
    """The sampling threshold was summed per thread, so its last bit followed the number of threads."""
    for seed in range(6):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(4000, 5))
        y = X[:, 0] + X[:, 1] * X[:, 2] + 0.3 * rng.normal(size=4000)
        predictions = []
        for num_threads in (1, 2, 3, 4):
            params = {
                "data_sample_strategy": "mvs",
                "bagging_fraction": 0.5,
                "bagging_freq": 1,
                "learning_rate": 0.3,
                "deterministic": True,
                "num_threads": num_threads,
                "device_type": "cpu",
                "verbosity": -1,
            }
            data = flc.Dataset(X, y, weight=np.random.default_rng(seed).integers(0, 3, size=4000).astype(float))
            predictions.append(flc.train(params, data, 50).predict(X))
        for prediction in predictions[1:]:
            np.testing.assert_array_equal(prediction, predictions[0])
