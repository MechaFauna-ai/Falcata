# coding: utf-8
"""Regression tests for native RollbackToIteration, cv(return_cvbooster=True), and train(keep_training_booster=True) (#1421)."""

import ctypes
import os

import numpy as np
import pytest

import falcata as flc
from falcata import engine as _engine

skip_unless_cuda = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA tests require TASK=cuda")
DEVICES = ["cpu", pytest.param("cuda", marks=skip_unless_cuda)]


def _make_regression_data(n=1500, n_features=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features)).astype(np.float64)
    y = (X[:, 0] * X[:, 1] + rng.normal(size=n)).astype(np.float32)
    return X, y


def _device_extra(device: str) -> dict:
    if device == "cuda":
        return {"device_type": "cuda", "quant_mode": "none", "cuda_plan": "auto,nonquant_deterministic:on"}
    return {"device_type": "cpu"}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "option",
    [
        {"model_shrink_rate": 0.05},
        {"model_shrink_rate": 0.5, "model_shrink_mode": "decreasing"},
        {"nesterov": True},
        {"nesterov": True, "nesterov_schedule": "constant", "nesterov_restart": False},
    ],
)
@pytest.mark.parametrize("force_py_loop", [False, True])
def test_cv_return_cvbooster_matches_reported_metric(device, option, force_py_loop, monkeypatch):
    """cv(return_cvbooster=True) with model_shrink_rate or nesterov reproduces reported metric in both C++ and Python loops."""
    if force_py_loop:
        monkeypatch.setattr(_engine, "_try_cpp_cv_loop", lambda **kwargs: None)
    X, y = _make_regression_data()
    fold = np.arange(len(y)) % 3
    folds = [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(3)]
    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 15,
        "learning_rate": 0.15,
        "verbose": -1,
        "seed": 7,
        "deterministic": True,
        **_device_extra(device),
        **option,
    }
    res = flc.cv(
        params,
        flc.Dataset(X, y),
        num_boost_round=150,
        folds=folds,
        callbacks=[flc.early_stopping(15, verbose=False)],
        return_cvbooster=True,
    )
    reported = float(res["valid l2-mean"][-1])
    cvb = res["cvbooster"]
    assert 0 < cvb.best_iteration < 150
    pred_l2 = float(
        np.mean(
            [
                np.mean((m.predict(X[t]) - y[t].astype(np.float64)) ** 2)
                for m, (_, t) in zip(cvb.boosters, folds, strict=True)
            ]
        )
    )
    eval_l2 = float(np.mean([m.eval_valid()[0][2] for m in cvb.boosters]))
    tol = 1e-10 if device == "cpu" else 1e-5
    np.testing.assert_allclose(pred_l2, reported, rtol=tol, atol=tol)
    np.testing.assert_allclose(eval_l2, reported, rtol=tol, atol=tol)
    for m in cvb.boosters:
        assert m.current_iteration() == m.best_iteration == cvb.best_iteration


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("lr", "shrink", "rounds", "patience"),
    [
        (0.15, 0.05, 150, 15),
        (0.5, 0.5, 200, 150),  # strong shrinkage over 150 discarded rounds: no 3e14 eval_valid blow-up!
    ],
)
def test_train_keep_training_booster_model_shrink_exact_eval_valid(device, lr, shrink, rounds, patience):
    """train(keep_training_booster=True) with model_shrink_rate matches logged valid metric and eval_valid() without drift."""
    X, y = _make_regression_data()
    dtr = flc.Dataset(X[:1000], y[:1000])
    dva = flc.Dataset(X[1000:], y[1000:], reference=dtr)
    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 15,
        "learning_rate": lr,
        "model_shrink_rate": shrink,
        "verbose": -1,
        "seed": 3,
        "deterministic": True,
        **_device_extra(device),
    }
    evals = {}
    bst = flc.train(
        params,
        dtr,
        num_boost_round=rounds,
        valid_sets=[dva],
        keep_training_booster=True,
        callbacks=[flc.early_stopping(patience, verbose=False), flc.record_evaluation(evals)],
    )
    assert 0 < bst.best_iteration < rounds
    assert bst.current_iteration() == bst.best_iteration
    reported = float(evals["valid_0"]["l2"][bst.best_iteration - 1])
    pred_l2 = float(np.mean((bst.predict(X[1000:]) - y[1000:].astype(np.float64)) ** 2))
    eval_l2 = float(bst.eval_valid()[0][2])
    tol = 1e-10 if device == "cpu" else 1e-5
    np.testing.assert_allclose(pred_l2, reported, rtol=tol, atol=tol)
    np.testing.assert_allclose(eval_l2, reported, rtol=tol, atol=tol)
    # Continued training after early stopping remains consistent with eval_valid.
    bst.update()
    pred_cont = float(np.mean((bst.predict(X[1000:], num_iteration=-1) - y[1000:].astype(np.float64)) ** 2))
    eval_cont = float(bst.eval_valid()[0][2])
    np.testing.assert_allclose(pred_cont, eval_cont, rtol=tol, atol=tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("force_py_loop", [False, True])
def test_cv_init_model_with_nesterov_and_early_stopping(device, force_py_loop, monkeypatch):
    """cv(init_model=..., nesterov=True, early_stopping=...) terminates and reproduces reported metric."""
    if force_py_loop:
        monkeypatch.setattr(_engine, "_try_cpp_cv_loop", lambda **kwargs: None)
    X, y = _make_regression_data()
    fold = np.arange(len(y)) % 3
    folds = [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(3)]
    base_params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "verbose": -1,
        "seed": 5,
        "deterministic": True,
        **_device_extra(device),
    }
    init_rounds = 20
    init_bst = flc.train(base_params, flc.Dataset(X, y), num_boost_round=init_rounds)
    cv_params = {**base_params, "learning_rate": 0.2, "nesterov": True}
    res = flc.cv(
        cv_params,
        flc.Dataset(X, y),
        num_boost_round=60,
        folds=folds,
        init_model=init_bst,
        callbacks=[flc.early_stopping(10, verbose=False)],
        return_cvbooster=True,
    )
    reported = float(res["valid l2-mean"][-1])
    cvb = res["cvbooster"]
    assert 0 < cvb.best_iteration < 60
    tol = 1e-10 if device == "cpu" else 1e-5
    for m in cvb.boosters:
        assert m.best_iteration == init_rounds + cvb.best_iteration
        assert m.current_iteration() == init_rounds + cvb.best_iteration
    pred_l2 = float(
        np.mean(
            [
                np.mean((m.predict(X[t]) - y[t].astype(np.float64)) ** 2)
                for m, (_, t) in zip(cvb.boosters, folds, strict=True)
            ]
        )
    )
    eval_l2 = float(np.mean([m.eval_valid()[0][2] for m in cvb.boosters]))
    np.testing.assert_allclose(pred_l2, reported, rtol=tol, atol=tol)
    np.testing.assert_allclose(eval_l2, reported, rtol=tol, atol=tol)


def test_cv_fpreproc_enabling_rescaling_per_fold():
    """fpreproc can enable model_shrink_rate or nesterov per fold while top-level params has neither."""
    X, y = _make_regression_data()
    fold = np.arange(len(y)) % 3
    folds = [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(3)]
    fold_idx = [0]

    def fpreproc(dtrain, dtest, params):
        idx = fold_idx[0]
        fold_idx[0] += 1
        p = dict(params)
        if idx == 0:
            p["model_shrink_rate"] = 0.05
        elif idx == 1:
            p["nesterov"] = True
        return dtrain, dtest, p

    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 15,
        "learning_rate": 0.15,
        "verbose": -1,
        "device_type": "cpu",
        "seed": 11,
        "deterministic": True,
    }
    res = flc.cv(
        params,
        flc.Dataset(X, y),
        num_boost_round=150,
        folds=folds,
        fpreproc=fpreproc,
        callbacks=[flc.early_stopping(15, verbose=False)],
        return_cvbooster=True,
    )
    reported = float(res["valid l2-mean"][-1])
    cvb = res["cvbooster"]
    pred_l2 = float(
        np.mean(
            [
                np.mean((m.predict(X[t]) - y[t].astype(np.float64)) ** 2)
                for m, (_, t) in zip(cvb.boosters, folds, strict=True)
            ]
        )
    )
    np.testing.assert_allclose(pred_l2, reported, rtol=1e-10, atol=1e-10)
    # Folds 0 and 1 were rolled back (rescaled), while fold 2 (plain GBDT) kept its extra trees.
    assert cvb.boosters[0].current_iteration() == cvb.best_iteration
    assert cvb.boosters[1].current_iteration() == cvb.best_iteration
    assert cvb.boosters[2].current_iteration() > cvb.best_iteration


@pytest.mark.parametrize(
    "schedule",
    [
        # Start with nesterov, disable mid-run -> early stop lands inside archived Nesterov phase
        lambda it: {"nesterov": it < 25},
        # Start with model_shrink_rate, disable mid-run -> early stop lands inside shrunk phase
        lambda it: {"model_shrink_rate": 0.1 if it < 35 else 0.0},
        # Start plain, enable model_shrink_rate mid-run -> early stop lands before or during shrink
        lambda it: {"model_shrink_rate": 0.0 if it < 8 else 0.1},
        # Switch from nesterov -> model_shrink_rate mid-run
        lambda it: (
            {"nesterov": True, "model_shrink_rate": 0.0} if it < 20 else {"nesterov": False, "model_shrink_rate": 0.1}
        ),
    ],
)
def test_reset_parameter_mid_training_keep_training_booster_and_cv(schedule):
    """reset_parameter toggling model_shrink_rate/nesterov mid-training still restores exact best checkpoint."""
    X, y = _make_regression_data(n=1200, seed=17)
    dtr = flc.Dataset(X[:800], y[:800])
    dva = flc.Dataset(X[800:], y[800:], reference=dtr)
    init_opt = schedule(0)
    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 15,
        "learning_rate": 0.25,
        "verbose": -1,
        "device_type": "cpu",
        "seed": 17,
        "deterministic": True,
        **init_opt,
    }

    def _reset_cb(env):
        if env.iteration > 0:
            prev = schedule(env.iteration - 1)
            cur = schedule(env.iteration)
            if cur != prev:
                env.model.reset_parameter(cur)

    _reset_cb.before_iteration = True
    evals = {}
    bst = flc.train(
        params,
        dtr,
        num_boost_round=60,
        valid_sets=[dva],
        keep_training_booster=True,
        callbacks=[_reset_cb, flc.early_stopping(15, verbose=False), flc.record_evaluation(evals)],
    )
    reported = float(evals["valid_0"]["l2"][bst.best_iteration - 1])
    pred_l2 = float(np.mean((bst.predict(X[800:]) - y[800:].astype(np.float64)) ** 2))
    eval_l2 = float(bst.eval_valid()[0][2])
    np.testing.assert_allclose(pred_l2, reported, rtol=1e-10, atol=1e-10)
    assert bst.current_iteration() == bst.best_iteration
    np.testing.assert_allclose(eval_l2, reported, rtol=1e-10, atol=1e-10)

    # Also verify keep_training_booster=False (Clone) matches exact reported metric!
    evals_clone = {}
    bst_clone = flc.train(
        params,
        flc.Dataset(X[:800], y[:800]),
        num_boost_round=60,
        valid_sets=[flc.Dataset(X[800:], y[800:])],
        keep_training_booster=False,
        callbacks=[_reset_cb, flc.early_stopping(15, verbose=False), flc.record_evaluation(evals_clone)],
    )
    rep_c = float(evals_clone["valid_0"]["l2"][bst_clone.best_iteration - 1])
    pred_c = float(np.mean((bst_clone.predict(X[800:]) - y[800:].astype(np.float64)) ** 2))
    np.testing.assert_allclose(pred_c, rep_c, rtol=1e-10, atol=1e-10)


def test_cv_did_not_meet_early_stopping_still_restores_best_iteration():
    """When early_stopping never exhausts patience but best_iteration < num_boost_round, returned CV models match."""
    X, y = _make_regression_data(n=900, seed=23)
    fold = np.arange(len(y)) % 3
    folds = [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(3)]
    for opt in [{"model_shrink_rate": 0.08}, {"nesterov": True}]:
        params = {
            "objective": "regression",
            "metric": "l2",
            "num_leaves": 15,
            "learning_rate": 0.25,
            "verbose": -1,
            "device_type": "cpu",
            "seed": 23,
            "deterministic": True,
            **opt,
        }
        res = flc.cv(
            params,
            flc.Dataset(X, y),
            num_boost_round=25,
            folds=folds,
            callbacks=[flc.early_stopping(50, verbose=False)],  # patience > rounds -> stop_reason == 2
            return_cvbooster=True,
        )
        cvb = res["cvbooster"]
        assert 0 < cvb.best_iteration < 25
        reported = float(res["valid l2-mean"][-1])
        pred_l2 = float(
            np.mean(
                [
                    np.mean((m.predict(X[t]) - y[t].astype(np.float64)) ** 2)
                    for m, (_, t) in zip(cvb.boosters, folds, strict=True)
                ]
            )
        )
        np.testing.assert_allclose(pred_l2, reported, rtol=1e-10, atol=1e-10)


def test_plain_gbdt_preserves_post_best_trees_on_keep_training_booster_and_cv():
    """Plain GBDT without rescaling or stateful objectives keeps post-best trees for backward compatibility."""
    X, y = _make_regression_data(n=900, seed=31)
    dtr = flc.Dataset(X[:600], y[:600])
    dva = flc.Dataset(X[600:], y[600:], reference=dtr)
    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 15,
        "learning_rate": 0.25,
        "verbose": -1,
        "device_type": "cpu",
        "seed": 31,
    }
    bst = flc.train(
        params,
        dtr,
        num_boost_round=80,
        valid_sets=[dva],
        keep_training_booster=True,
        callbacks=[flc.early_stopping(5, verbose=False)],
    )
    assert 0 < bst.best_iteration < bst.current_iteration()
    assert not bst._needs_prefix_rollback(bst.best_iteration)


def test_direct_rollback_to_iteration_and_prefix_save_model():
    """Direct Booster.rollback_to_iteration() and model_to_string(num_iteration=k) restore exact shrunk checkpoints."""
    X, y = _make_regression_data(n=600, seed=41)
    dtr = flc.Dataset(X[:400], y[:400])
    dva = flc.Dataset(X[400:], y[400:], reference=dtr)
    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 15,
        "learning_rate": 0.2,
        "model_shrink_rate": 0.15,
        "verbose": -1,
        "device_type": "cpu",
        "seed": 41,
        "deterministic": True,
    }
    ref8 = flc.train(params, flc.Dataset(X[:400], y[:400]), num_boost_round=8)
    bst = flc.train(params, dtr, num_boost_round=25, valid_sets=[dva], keep_training_booster=True)

    # Prefix model_to_string(num_iteration=8) before rollback matches exact 8-round reference.
    loaded8 = flc.Booster(model_str=bst.model_to_string(num_iteration=8))
    np.testing.assert_allclose(loaded8.predict(X[400:]), ref8.predict(X[400:]), rtol=1e-11, atol=1e-11)

    # Direct rollback_to_iteration(8) matches exact 8-round reference.
    bst.rollback_to_iteration(8)
    assert bst.current_iteration() == 8
    np.testing.assert_allclose(bst.predict(X[400:]), ref8.predict(X[400:]), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        bst.eval_valid()[0][2],
        np.mean((ref8.predict(X[400:]) - y[400:].astype(np.float64)) ** 2),
        rtol=1e-11,
        atol=1e-11,
    )

    # Rollback to 0 leaves 0 trees and finite scores; negative raises FalcataError.
    bst.rollback_to_iteration(0)
    assert bst.current_iteration() == 0
    with pytest.raises(flc.basic.FalcataError, match="target_iteration"):
        bst.rollback_to_iteration(-1)


@pytest.mark.parametrize("device", DEVICES)
def test_strong_shrinkage_exact_after_predict_flush_and_chained_rollback(device):
    """Unscaled snapshots keep rollback and prefix serialization exact after FlushLazyShrinkage() (0.75^150)."""
    X, y = _make_regression_data(n=600, seed=51)
    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 15,
        "learning_rate": 0.5,
        "model_shrink_rate": 0.5,
        "verbose": -1,
        "seed": 51,
        "deterministic": True,
        **_device_extra(device),
    }
    tol = 1e-10 if device == "cpu" else 1e-5
    ref10 = flc.train(params, flc.Dataset(X[:400], y[:400]), num_boost_round=10)
    ref10_pred = ref10.predict(X[400:])
    ref10_l2 = float(np.mean((ref10_pred - y[400:].astype(np.float64)) ** 2))

    # Case 1: call predict() (flushes lazy shrinkage at round 160) -> prefix save -> rollback to 10.
    dtr1 = flc.Dataset(X[:400], y[:400])
    dva1 = flc.Dataset(X[400:], y[400:], reference=dtr1)
    bst1 = flc.train(params, dtr1, num_boost_round=160, valid_sets=[dva1], keep_training_booster=True)
    _ = bst1.predict(X[400:])  # forces FlushLazyShrinkage() with 0.75^159 ~ 1.4e-20
    loaded10 = flc.Booster(model_str=bst1.model_to_string(num_iteration=10))
    np.testing.assert_allclose(loaded10.predict(X[400:]), ref10_pred, rtol=tol, atol=tol)
    bst1.rollback_to_iteration(10)
    np.testing.assert_allclose(bst1.predict(X[400:]), ref10_pred, rtol=tol, atol=tol)
    np.testing.assert_allclose(bst1.eval_valid()[0][2], ref10_l2, rtol=tol, atol=tol)

    # Case 2: chained rollbacks (160 -> 159 -> 10) without intervening predict().
    dtr2 = flc.Dataset(X[:400], y[:400])
    dva2 = flc.Dataset(X[400:], y[400:], reference=dtr2)
    bst2 = flc.train(params, dtr2, num_boost_round=160, valid_sets=[dva2], keep_training_booster=True)
    bst2.rollback_to_iteration(159)
    bst2.rollback_to_iteration(10)
    np.testing.assert_allclose(bst2.predict(X[400:]), ref10_pred, rtol=tol, atol=tol)
    np.testing.assert_allclose(bst2.eval_valid()[0][2], ref10_l2, rtol=tol, atol=tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("xgboost_dart_mode", [False, True])
def test_dart_rollback_to_iteration_and_prefix_save(device, xgboost_dart_mode):
    """DART reverses historical tree normalization on rollback_to_iteration, rollback_one_iter, and prefix save."""
    X, y = _make_regression_data(n=500, seed=53)
    params = {
        "boosting": "dart",
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 15,
        "learning_rate": 0.15,
        "drop_rate": 0.5,
        "skip_drop": 0.0,
        "drop_seed": 19,
        "xgboost_dart_mode": xgboost_dart_mode,
        "verbose": -1,
        "seed": 53,
        "deterministic": True,
        **_device_extra(device),
    }
    tol = 1e-10 if device == "cpu" else 1e-5
    ref10 = flc.train(params, flc.Dataset(X[:350], y[:350]), num_boost_round=10)
    ref10_pred = ref10.predict(X[350:])
    ref15 = flc.train(params, flc.Dataset(X[:350], y[:350]), num_boost_round=15)
    ref15_pred = ref15.predict(X[350:])

    dtr = flc.Dataset(X[:350], y[:350])
    dva = flc.Dataset(X[350:], y[350:], reference=dtr)
    bst = flc.train(params, dtr, num_boost_round=20, valid_sets=[dva], keep_training_booster=True)
    assert bst._needs_prefix_rollback(10)

    # Prefix serialization restores exact 10-round DART weights.
    loaded10 = flc.Booster(model_str=bst.model_to_string(num_iteration=10))
    np.testing.assert_allclose(loaded10.predict(X[350:]), ref10_pred, rtol=tol, atol=tol)

    # Single-step rollback from 20 -> 19 matches fresh 19-round DART.
    ref19 = flc.train(params, flc.Dataset(X[:350], y[:350]), num_boost_round=19)
    bst.rollback_one_iter()
    np.testing.assert_allclose(bst.predict(X[350:]), ref19.predict(X[350:]), rtol=tol, atol=tol)

    # Bulk rollback 19 -> 10 matches fresh 10-round DART, and continuing 5 rounds matches fresh 15-round DART.
    bst.rollback_to_iteration(10)
    assert bst.current_iteration() == 10
    np.testing.assert_allclose(bst.predict(X[350:]), ref10_pred, rtol=tol, atol=tol)
    np.testing.assert_allclose(
        bst.eval_valid()[0][2],
        float(np.mean((ref10_pred - y[350:].astype(np.float64)) ** 2)),
        rtol=tol,
        atol=tol,
    )
    for _ in range(5):
        bst.update()
    np.testing.assert_allclose(bst.predict(X[350:]), ref15_pred, rtol=tol, atol=tol)


def test_rf_rollback_to_iteration_double_precision_shifted_target():
    """RF bulk rollback rebuilds averaged scores once in double precision without float32 reciprocal drift."""
    X, y_base = _make_regression_data(n=500, seed=59)
    y = (y_base.astype(np.float64) + 100_000.0).astype(np.float32)
    dtr = flc.Dataset(X[:350], y[:350])
    dva = flc.Dataset(X[350:], y[350:], reference=dtr)
    params = {
        "boosting": "rf",
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 15,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "verbose": -1,
        "device_type": "cpu",
        "seed": 59,
        "deterministic": True,
    }
    bst = flc.train(params, dtr, num_boost_round=200, valid_sets=[dva], keep_training_booster=True)
    bst.rollback_to_iteration(10)
    assert bst.current_iteration() == 10
    pred_l2 = float(np.mean((bst.predict(X[350:]) - y[350:].astype(np.float64)) ** 2))
    eval_l2 = float(bst.eval_valid()[0][2])
    np.testing.assert_allclose(eval_l2, pred_l2, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_nesterov_reactivation_across_on_off_on_and_reset_training_data(device):
    """Rolling back into an earlier Nesterov phase restores momentum and survives ResetTrainingData & objective reset."""
    X, y = _make_regression_data(n=500, seed=61)
    tol = 1e-10 if device == "cpu" else 1e-5
    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 15,
        "learning_rate": 0.15,
        "nesterov": True,
        "nesterov_max_momentum": 0.6,
        "verbose": -1,
        "seed": 61,
        "deterministic": True,
        **_device_extra(device),
    }
    ref6 = flc.train(params, flc.Dataset(X[:350], y[:350]), num_boost_round=6)
    ref6_pred = ref6.predict(X[350:])
    ref9 = flc.train(params, flc.Dataset(X[:350], y[:350]), num_boost_round=9)
    ref9_pred = ref9.predict(X[350:])

    # 1. Nesterov on (10) -> off (5) -> on (5) -> rollback to 6 -> continue 3 rounds matches uninterrupted 9 rounds.
    dtr = flc.Dataset(X[:350], y[:350])
    dva = flc.Dataset(X[350:], y[350:], reference=dtr)
    bst = flc.Booster(params, dtr)
    bst.add_valid(dva, "valid_0")
    for _ in range(10):
        bst.update()
    bst.reset_parameter({"nesterov": False})
    for _ in range(5):
        bst.update()
    bst.reset_parameter({"nesterov": True})
    for _ in range(5):
        bst.update()
    bst.rollback_to_iteration(6)
    np.testing.assert_allclose(bst.predict(X[350:]), ref6_pred, rtol=tol, atol=tol)
    for _ in range(3):
        bst.update()
    np.testing.assert_allclose(bst.predict(X[350:]), ref9_pred, rtol=tol, atol=tol)

    # 2. Nesterov on (10) -> off -> update(train_set=copy) -> rollback to 6 still restores exact round-6 weights.
    bst2 = flc.Booster(params, flc.Dataset(X[:350], y[:350]))
    for _ in range(10):
        bst2.update()
    bst2.reset_parameter({"nesterov": False})
    bst2.update(train_set=flc.Dataset(X[:350].copy(), y[:350].copy()))
    assert bst2._needs_prefix_rollback(6)
    bst2.rollback_to_iteration(6)
    np.testing.assert_allclose(bst2.predict(X[350:]), ref6_pred, rtol=tol, atol=tol)

    # 3. Nesterov on (10) -> objective change + nesterov=False (3 rounds) -> rollback to 6 matches ref6.
    bst3 = flc.Booster(params, flc.Dataset(X[:350], y[:350]))
    for _ in range(10):
        bst3.update()
    bst3.reset_parameter({"objective": "huber", "nesterov": False})
    for _ in range(3):
        bst3.update()
    assert bst3._needs_prefix_rollback(6)
    bst3.rollback_to_iteration(6)
    np.testing.assert_allclose(bst3.predict(X[350:]), ref6_pred, rtol=tol, atol=tol)


def test_rollback_one_iter_into_archived_nesterov_phase_and_refit_clears_history():
    """rollback_one_iter crossing into an archived Nesterov phase stays exact; refit clears old rescaling history."""
    X, y = _make_regression_data(n=450, seed=67)
    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 15,
        "learning_rate": 0.15,
        "nesterov": True,
        "verbose": -1,
        "device_type": "cpu",
        "seed": 67,
        "deterministic": True,
    }
    ref9 = flc.train(params, flc.Dataset(X[:300], y[:300]), num_boost_round=9)
    dtr = flc.Dataset(X[:300], y[:300])
    dva = flc.Dataset(X[300:], y[300:], reference=dtr)
    bst = flc.Booster(params, dtr)
    bst.add_valid(dva, "valid_0")
    for _ in range(10):
        bst.update()
    bst.reset_parameter({"nesterov": False})
    bst.rollback_one_iter()  # crosses from 10 -> 9 inside archived Nesterov phase
    np.testing.assert_allclose(bst.predict(X[300:]), ref9.predict(X[300:]), rtol=1e-10, atol=1e-10)
    bst.update()
    np.testing.assert_allclose(
        bst.eval_valid()[0][2],
        float(np.mean((bst.predict(X[300:]) - y[300:].astype(np.float64)) ** 2)),
        rtol=1e-10,
        atol=1e-10,
    )

    # Refit clears historical rescaling so subsequent prefix save/rollback does not divide refitted leaves.
    for opt in [{"model_shrink_rate": 0.15}, {"nesterov": True}]:
        p = {**params, "nesterov": False, **opt}
        dtr_r = flc.Dataset(X[:300], y[:300])
        b = flc.train(p, dtr_r, num_boost_round=12, keep_training_booster=True)
        # 1. Public refit() returns a fresh refitted Booster whose prefix serialization uses refitted leaves.
        refitted = b.refit(X[:300], y[:300] * 2.0, decay_rate=0.0)
        assert not refitted._needs_prefix_rollback(6)
        pred_refit_prefix = refitted.predict(X[300:], num_iteration=6)
        loaded_refit_prefix = flc.Booster(model_str=refitted.model_to_string(num_iteration=6))
        np.testing.assert_allclose(loaded_refit_prefix.predict(X[300:]), pred_refit_prefix, rtol=1e-10, atol=1e-10)

        # 2. In-place FLC_BoosterRefit on a live training Booster clears old shrink/Nesterov history.
        leaf_preds = np.ascontiguousarray(b.predict(X[:300], pred_leaf=True), dtype=np.int32)
        flc.basic._safe_call(
            flc.basic._LIB.FLC_BoosterRefit(
                b._handle,
                leaf_preds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int32(leaf_preds.shape[0]),
                ctypes.c_int32(leaf_preds.shape[1]),
            )
        )
        assert not b._needs_prefix_rollback(6)
        pred_inplace_prefix = b.predict(X[300:], num_iteration=6)
        loaded_inplace_prefix = flc.Booster(model_str=b.model_to_string(num_iteration=6))
        np.testing.assert_allclose(loaded_inplace_prefix.predict(X[300:]), pred_inplace_prefix, rtol=1e-10, atol=1e-10)
        b.rollback_to_iteration(6)
        np.testing.assert_allclose(b.predict(X[300:]), pred_inplace_prefix, rtol=1e-10, atol=1e-10)


def test_fairgbm_deep_rollback_and_negbin_reset_parameter_history():
    """FairGBM retains dual history past 512 rounds; NegBin preserves dispersion history across reset_parameter."""
    rng = np.random.default_rng(71)
    n = 400
    X = rng.normal(size=(n, 5)).astype(np.float64)
    # 1. FairGBM > 512 rounds rolled back to round 5 matches fresh 6-round FairGBM after 1 more update.
    y_bin = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.5, size=n) > 0).astype(np.float32)
    groups = (X[:, 2] > 0).astype(np.int32)
    fg_params = {
        "objective": "fairgbm",
        "constraint_type": "fpr",
        "multiplier_learning_rate": 0.5,
        "num_leaves": 7,
        "learning_rate": 0.1,
        "verbose": -1,
        "device_type": "cpu",
        "seed": 71,
        "deterministic": True,
    }
    d_fg_ref = flc.Dataset(X[:300], y_bin[:300])
    d_fg_ref.set_constraint_group(groups[:300])
    fg_ref6 = flc.train(fg_params, d_fg_ref, num_boost_round=6)

    d_fg = flc.Dataset(X[:300], y_bin[:300])
    d_fg.set_constraint_group(groups[:300])
    fg_bst = flc.train(fg_params, d_fg, num_boost_round=530, keep_training_booster=True)
    assert fg_bst._needs_prefix_rollback(5)
    fg_bst.rollback_to_iteration(5)
    fg_bst.update()
    np.testing.assert_allclose(fg_bst.predict(X[300:]), fg_ref6.predict(X[300:]), rtol=1e-10, atol=1e-10)

    # 2. NegBin with estimated dispersion preserves dispersion_history_ across redundant reset_parameter.
    mu = np.exp(0.5 + 0.6 * X[:, 0] - 0.3 * X[:, 1])
    y_cnt = rng.negative_binomial(2.0, 2.0 / (2.0 + mu)).astype(np.float32)
    nb_params = {
        "objective": "negative_binomial",
        "negbin_estimate_dispersion": True,
        "negbin_dispersion": 5.0,
        "num_leaves": 7,
        "learning_rate": 0.1,
        "verbose": -1,
        "device_type": "cpu",
        "seed": 71,
        "deterministic": True,
    }
    nb_ref6 = flc.train(nb_params, flc.Dataset(X[:300], y_cnt[:300]), num_boost_round=6)
    nb_bst = flc.train(nb_params, flc.Dataset(X[:300], y_cnt[:300]), num_boost_round=20, keep_training_booster=True)
    nb_bst.reset_parameter({"objective": "negative_binomial"})
    assert nb_bst._needs_prefix_rollback(5)
    nb_bst.rollback_to_iteration(5)
    nb_bst.update()
    np.testing.assert_allclose(nb_bst.predict(X[300:]), nb_ref6.predict(X[300:]), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("option", [{"model_shrink_rate": 0.08}, {"nesterov": True}])
def test_cv_multiclass_return_cvbooster_matches_reported_metric(device, option):
    """Multiclass cv(return_cvbooster=True) with model_shrink_rate or nesterov matches reported multi_logloss."""
    rng = np.random.default_rng(79)
    n = 900
    X = rng.normal(size=(n, 6)).astype(np.float64)
    logits = np.column_stack([X[:, 0] - X[:, 1], X[:, 1] + 0.5 * X[:, 2], -X[:, 0] + X[:, 2]])
    y = np.argmax(logits + rng.normal(scale=0.9, size=logits.shape), axis=1).astype(np.float32)
    fold = np.arange(n) % 3
    folds = [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(3)]
    params = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "num_leaves": 15,
        "learning_rate": 0.2,
        "verbose": -1,
        "seed": 79,
        "deterministic": True,
        **_device_extra(device),
        **option,
    }
    res = flc.cv(
        params,
        flc.Dataset(X, y),
        num_boost_round=100,
        folds=folds,
        callbacks=[flc.early_stopping(12, verbose=False)],
        return_cvbooster=True,
    )
    reported = float(res["valid multi_logloss-mean"][-1])
    cvb = res["cvbooster"]
    assert 0 < cvb.best_iteration < 100
    fold_losses = []
    for m, (_, t) in zip(cvb.boosters, folds, strict=True):
        probs = np.clip(m.predict(X[t]), 1e-15, 1.0)
        fold_losses.append(float(-np.mean(np.log(probs[np.arange(len(t)), y[t].astype(int)]))))
    tol = 1e-10 if device == "cpu" else 1e-5
    np.testing.assert_allclose(float(np.mean(fold_losses)), reported, rtol=tol, atol=tol)
    np.testing.assert_allclose(
        float(np.mean([m.eval_valid()[0][2] for m in cvb.boosters])), reported, rtol=tol, atol=tol
    )


def test_rollback_python_input_validation_and_transactional_failure():
    """Python binding rejects int32 overflow/non-ints; invalid init_score leaves booster intact on rollback error."""
    X, y = _make_regression_data(n=300, seed=83)
    dtr = flc.Dataset(X[:200], y[:200])
    dva = flc.Dataset(X[200:], y[200:], reference=dtr)
    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 7,
        "learning_rate": 0.1,
        "model_shrink_rate": 0.1,
        "verbose": -1,
        "device_type": "cpu",
        "seed": 83,
    }
    bst = flc.train(params, dtr, num_boost_round=10, valid_sets=[dva], keep_training_booster=True)
    # 2**32 must NOT silently wrap to 0 and wipe all trees!
    with pytest.raises(OverflowError, match="32-bit signed integer"):
        bst.rollback_to_iteration(1 << 32)
    with pytest.raises(OverflowError, match="32-bit signed integer"):
        bst._needs_prefix_rollback(1 << 32)
    with pytest.raises(TypeError, match="must be an int"):
        bst.rollback_to_iteration(True)
    with pytest.raises(TypeError, match="must be an int"):
        bst.rollback_to_iteration(5.5)  # type: ignore[arg-type]
    assert bst.current_iteration() == 10

    # Transactional check: corrupting dtr's init_score to wrong width must fail BEFORE discarding trees.
    orig_eval = bst.eval_valid()[0][2]
    dtr.set_init_score(np.zeros((200, 2), dtype=np.float64))
    with pytest.raises(flc.basic.FalcataError, match="init_score"):
        bst.rollback_to_iteration(5)
    assert bst.current_iteration() == 10
    np.testing.assert_allclose(bst.eval_valid()[0][2], orig_eval, rtol=1e-12, atol=1e-12)


def test_set_leaf_output_persists_across_shrink_and_rollback():
    """Editing a leaf via set_leaf_output() survives subsequent updates, flushes, and rollbacks."""
    X, y = _make_regression_data(n=400, seed=89)
    dtr = flc.Dataset(X[:250], y[:250])
    dva = flc.Dataset(X[250:], y[250:], reference=dtr)
    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 7,
        "learning_rate": 0.2,
        "model_shrink_rate": 0.2,
        "verbose": -1,
        "device_type": "cpu",
        "seed": 89,
        "deterministic": True,
    }
    bst = flc.train(params, dtr, num_boost_round=8, valid_sets=[dva], keep_training_booster=True)
    # Trigger flush, then edit leaf 0 of tree 2 by +10.0.
    _ = bst.predict(X[250:])
    orig_val = bst.get_leaf_output(2, 0)
    edited_val = orig_val + 10.0
    bst.set_leaf_output(2, 0, edited_val)
    # Train 3 more rounds (shrinks tree 2 by (1 - 0.2*0.2)^3 = 0.96^3), then rollback to 8.
    for _ in range(3):
        bst.update()
    expected_after_3 = edited_val * (0.96**3)
    np.testing.assert_allclose(bst.get_leaf_output(2, 0), expected_after_3, rtol=1e-12, atol=1e-12)
    bst.rollback_to_iteration(8)
    np.testing.assert_allclose(bst.get_leaf_output(2, 0), edited_val, rtol=1e-12, atol=1e-12)


def test_dart_rollback_with_pending_drop_and_post_shuffle():
    """DART rollback restores pending GetTrainingScore() drops and tracks history offset after shuffle_models."""
    X, y = _make_regression_data(n=400, seed=97)
    params = {
        "boosting": "dart",
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 7,
        "learning_rate": 0.15,
        "drop_rate": 0.5,
        "skip_drop": 0.0,
        "drop_seed": 23,
        "verbose": -1,
        "device_type": "cpu",
        "seed": 97,
        "deterministic": True,
    }
    ref10 = flc.train(params, flc.Dataset(X[:280], y[:280]), num_boost_round=10)
    ref10_pred = ref10.predict(X[280:])

    dtr = flc.Dataset(X[:280], y[:280])
    dva = flc.Dataset(X[280:], y[280:], reference=dtr)
    bst = flc.train(params, dtr, num_boost_round=16, valid_sets=[dva], keep_training_booster=True)
    # Trigger GetTrainingScore() -> pending DART drop before rollback!
    _ = bst.eval_train(feval=lambda preds, ds: ("dummy", float(np.mean(preds)), False))
    bst.rollback_to_iteration(10)
    np.testing.assert_allclose(bst.predict(X[280:]), ref10_pred, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        bst.eval_valid()[0][2],
        float(np.mean((ref10_pred - y[280:].astype(np.float64)) ** 2)),
        rtol=1e-10,
        atol=1e-10,
    )

    # Shuffle at round 10, train 4 more rounds (10 -> 14), rollback to 11 must undo rounds 11..13 cleanly.
    bst.shuffle_models(0, 10)
    bst.update()  # round 11
    pred11 = bst.predict(X[280:]).copy()
    for _ in range(3):
        bst.update()  # rounds 12..14
    bst.rollback_to_iteration(11)
    assert bst.current_iteration() == 11
    np.testing.assert_allclose(bst.predict(X[280:]), pred11, rtol=1e-10, atol=1e-10)
