# coding: utf-8
"""Parity and edge-case tests for the C++ multi-iteration training loop."""

import numpy as np
import pytest

import falcata as flc
from falcata import engine


def _make_regression_data(n_train=180, n_valid=80, n_features=6, seed=0):
    rng = np.random.default_rng(seed)
    X_tr = rng.standard_normal((n_train, n_features)).astype(np.float32)
    w = rng.standard_normal(n_features).astype(np.float32)
    y_tr = (X_tr @ w + 0.5 * rng.standard_normal(n_train)).astype(np.float32)
    X_va = rng.standard_normal((n_valid, n_features)).astype(np.float32)
    y_va = (X_va @ w + 0.5 * rng.standard_normal(n_valid)).astype(np.float32)
    return X_tr, y_tr, X_va, y_va


def _make_binary_data(n_train=200, n_valid=100, n_features=6, seed=1):
    rng = np.random.default_rng(seed)
    X_tr = rng.standard_normal((n_train, n_features)).astype(np.float32)
    w = rng.standard_normal(n_features).astype(np.float32)
    y_tr = ((X_tr @ w + 0.6 * rng.standard_normal(n_train)) > 0).astype(np.int32)
    X_va = rng.standard_normal((n_valid, n_features)).astype(np.float32)
    y_va = ((X_va @ w + 0.6 * rng.standard_normal(n_valid)) > 0).astype(np.int32)
    return X_tr, y_tr, X_va, y_va


def _run_both_paths(monkeypatch, run_fn):
    """Run ``run_fn`` with the C++ fast path and with the Python fallback loop."""
    fast_res = run_fn()
    monkeypatch.setattr(engine, "_try_cpp_train_loop", lambda **kwargs: None)
    py_res = run_fn()
    return fast_res, py_res


def _assert_models_equal(bst_fast, bst_py):
    assert bst_fast.current_iteration() == bst_py.current_iteration()
    assert bst_fast.best_iteration == bst_py.best_iteration
    assert bst_fast.best_score == bst_py.best_score
    assert bst_fast.model_to_string() == bst_py.model_to_string()


@pytest.mark.parametrize(
    "extra_params",
    [
        {},
        {"feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1},
        {"boosting_type": "dart"},
    ],
)
def test_cpp_loop_no_valid_sets_parity(monkeypatch, extra_params):
    X_tr, y_tr, _, _ = _make_regression_data()
    params = {
        "objective": "regression",
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.1,
        "deterministic": True,
        "seed": 42,
        "num_threads": 2,
        "device": "cpu",
        "verbose": -1,
        **extra_params,
    }

    def _run():
        ds = flc.Dataset(X_tr, label=y_tr)
        return flc.train(params, ds, num_boost_round=25, keep_training_booster=True)

    bst_fast, bst_py = _run_both_paths(monkeypatch, _run)
    _assert_models_equal(bst_fast, bst_py)


def test_cpp_loop_valid_sets_no_callbacks_parity(monkeypatch):
    X_tr, y_tr, X_va, y_va = _make_regression_data()
    params = {
        "objective": "regression",
        "metric": ["l2", "l1"],
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.1,
        "deterministic": True,
        "seed": 11,
        "num_threads": 2,
        "device": "cpu",
        "verbose": -1,
    }

    def _run():
        ds_tr = flc.Dataset(X_tr, label=y_tr, free_raw_data=False)
        ds_va = flc.Dataset(X_va, label=y_va, reference=ds_tr, free_raw_data=False)
        return flc.train(params, ds_tr, num_boost_round=20, valid_sets=[ds_tr, ds_va], valid_names=["tr", "va"])

    bst_fast, bst_py = _run_both_paths(monkeypatch, _run)
    _assert_models_equal(bst_fast, bst_py)


@pytest.mark.parametrize("eval_freq", [1, 3])
@pytest.mark.parametrize("first_metric_only", [False, True])
@pytest.mark.parametrize("min_iterations", [0, 6, 40])
@pytest.mark.parametrize("min_delta", [0.0, 0.01, [0.0, 0.02]])
def test_cpp_loop_early_stopping_and_record_parity(
    monkeypatch, eval_freq, first_metric_only, min_iterations, min_delta
):
    X_tr, y_tr, X_va, y_va = _make_regression_data(seed=7)
    params = {
        "objective": "regression",
        "metric": ["l2", "l1"],
        "num_leaves": 31,
        "min_data_in_leaf": 3,
        "learning_rate": 0.25,
        "deterministic": True,
        "seed": 7,
        "num_threads": 2,
        "device": "cpu",
        "verbose": -1,
    }

    def _run():
        ds_tr = flc.Dataset(X_tr, label=y_tr, free_raw_data=False)
        ds_va = flc.Dataset(X_va, label=y_va, reference=ds_tr, free_raw_data=False)
        evals = {}
        es_cb = flc.early_stopping(
            stopping_rounds=3,
            first_metric_only=first_metric_only,
            verbose=False,
            min_delta=min_delta,
            min_iterations=min_iterations,
        )
        bst = flc.train(
            params,
            ds_tr,
            num_boost_round=30,
            valid_sets=[ds_tr, ds_va],
            valid_names=["tr", "va"],
            callbacks=[flc.record_evaluation(evals), es_cb],
            eval_freq=eval_freq,
            keep_training_booster=True,
        )
        return bst, evals, es_cb

    (bst_fast, evals_fast, es_fast), (bst_py, evals_py, es_py) = _run_both_paths(monkeypatch, _run)
    _assert_models_equal(bst_fast, bst_py)
    assert evals_fast == evals_py
    assert es_fast.best_iter == es_py.best_iter
    assert es_fast.best_score == es_py.best_score
    assert es_fast.evals_since_best == es_py.evals_since_best
    assert es_fast.best_score_list == es_py.best_score_list


def test_cpp_loop_higher_better_auc_and_log_output_parity(monkeypatch):
    X_tr, y_tr, X_va, y_va = _make_binary_data(seed=3)
    params = {
        "objective": "binary",
        "metric": ["auc", "binary_logloss"],
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.2,
        "deterministic": True,
        "seed": 3,
        "num_threads": 2,
        "device": "cpu",
        "verbose": -1,
    }

    def _run():
        records = []

        class _CaptureLogger:
            def info(self, msg):
                records.append(("INFO", msg))

            def warning(self, msg):
                records.append(("WARNING", msg))

        previous_logger = (flc.basic._LOGGER, flc.basic._INFO_METHOD_NAME, flc.basic._WARNING_METHOD_NAME)
        flc.register_logger(_CaptureLogger())
        try:
            ds_tr = flc.Dataset(X_tr, label=y_tr)
            ds_va = flc.Dataset(X_va, label=y_va, reference=ds_tr)
            evals = {}
            bst = flc.train(
                params,
                ds_tr,
                num_boost_round=25,
                valid_sets=[ds_va],
                valid_names=["val"],
                callbacks=[
                    flc.log_evaluation(period=3),
                    flc.record_evaluation(evals),
                    flc.early_stopping(stopping_rounds=4, verbose=True),
                ],
                eval_freq=2,
                keep_training_booster=True,
            )
            return bst, evals, records
        finally:
            flc.register_logger(*previous_logger)

    (bst_fast, evals_fast, logs_fast), (bst_py, evals_py, logs_py) = _run_both_paths(monkeypatch, _run)
    _assert_models_equal(bst_fast, bst_py)
    assert evals_fast == evals_py
    assert logs_fast == logs_py


def test_cpp_loop_init_model_continuation_parity(monkeypatch):
    X_tr, y_tr, X_va, y_va = _make_regression_data(seed=19)
    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.15,
        "deterministic": True,
        "seed": 19,
        "num_threads": 2,
        "device": "cpu",
        "verbose": -1,
    }

    def _run():
        ds_tr = flc.Dataset(X_tr, label=y_tr, free_raw_data=False)
        ds_va = flc.Dataset(X_va, label=y_va, reference=ds_tr, free_raw_data=False)
        init_bst = flc.train(params, ds_tr, num_boost_round=5, keep_training_booster=True)
        evals = {}
        bst = flc.train(
            params,
            ds_tr,
            num_boost_round=20,
            valid_sets=[ds_va],
            init_model=init_bst,
            callbacks=[flc.record_evaluation(evals), flc.early_stopping(3, verbose=False, min_iterations=10)],
            keep_training_booster=True,
        )
        return bst, evals

    (bst_fast, evals_fast), (bst_py, evals_py) = _run_both_paths(monkeypatch, _run)
    _assert_models_equal(bst_fast, bst_py)
    assert evals_fast == evals_py


def test_cpp_loop_callback_reuse_and_custom_feval_eval_freq(monkeypatch):
    X_tr, y_tr, X_va, y_va = _make_regression_data(seed=23)
    params = {
        "objective": "regression",
        "metric": "None",
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.15,
        "deterministic": True,
        "seed": 23,
        "num_threads": 2,
        "device": "cpu",
        "verbose": -1,
    }

    def custom_mse(preds, dataset):
        y = dataset.get_label()
        return "custom_mse", float(np.mean((preds - y) ** 2)), False

    def _run():
        evals = {"stale": {"x": [1.0]}}
        rec_cb = flc.record_evaluation(evals)
        es_cb = flc.early_stopping(2, verbose=False)
        ds_tr = flc.Dataset(X_tr, label=y_tr)
        ds_va = flc.Dataset(X_va, label=y_va, reference=ds_tr)
        # First run with custom feval + eval_freq > 1
        bst1 = flc.train(
            params,
            ds_tr,
            num_boost_round=20,
            valid_sets=[ds_va],
            feval=custom_mse,
            callbacks=[rec_cb, es_cb],
            eval_freq=3,
            keep_training_booster=True,
        )
        # Reuse the same callbacks on a second run with no valid_sets -> evals cleared!
        bst2 = flc.train(
            params,
            ds_tr,
            num_boost_round=5,
            callbacks=[rec_cb, es_cb],
            keep_training_booster=True,
        )
        return bst1, bst2, dict(evals)

    (bst1_f, bst2_f, evals_f), (bst1_p, bst2_p, evals_p) = _run_both_paths(monkeypatch, _run)
    _assert_models_equal(bst1_f, bst1_p)
    _assert_models_equal(bst2_f, bst2_p)
    assert evals_f == evals_p == {}


def test_cpp_loop_reordered_callbacks_fallback_parity(monkeypatch):
    X_tr, y_tr, X_va, y_va = _make_regression_data(seed=31)
    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 31,
        "min_data_in_leaf": 3,
        "learning_rate": 0.3,
        "deterministic": True,
        "seed": 31,
        "num_threads": 2,
        "device": "cpu",
        "verbose": -1,
    }

    def _run():
        ds_tr = flc.Dataset(X_tr, label=y_tr, free_raw_data=False)
        ds_va = flc.Dataset(X_va, label=y_va, reference=ds_tr, free_raw_data=False)
        evals = {}
        rec_cb = flc.record_evaluation(evals)
        es_cb = flc.early_stopping(2, verbose=False)
        # Force record_evaluation to run AFTER early_stopping -> must skip recording on stop iter.
        rec_cb.order = 50
        bst = flc.train(
            params,
            ds_tr,
            num_boost_round=30,
            valid_sets=[ds_va],
            callbacks=[rec_cb, es_cb],
            keep_training_booster=True,
        )
        return bst, evals

    (bst_fast, evals_fast), (bst_py, evals_py) = _run_both_paths(monkeypatch, _run)
    _assert_models_equal(bst_fast, bst_py)
    assert evals_fast == evals_py


def test_cpp_loop_sklearn_regressor_parity(monkeypatch):
    X_tr, y_tr, X_va, y_va = _make_regression_data(seed=41)

    def _run():
        reg_no_eval = flc.FalcataRegressor(
            n_estimators=25,
            num_leaves=15,
            min_child_samples=5,
            learning_rate=0.1,
            deterministic=True,
            random_state=41,
            n_jobs=2,
            device="cpu",
            verbose=-1,
        )
        reg_no_eval.fit(X_tr, y_tr)

        reg_es = flc.FalcataRegressor(
            n_estimators=40,
            num_leaves=31,
            min_child_samples=3,
            learning_rate=0.25,
            deterministic=True,
            random_state=41,
            n_jobs=2,
            device="cpu",
            verbose=-1,
        )
        reg_es.fit(X_tr, y_tr, eval_X=X_va, eval_y=y_va, callbacks=[flc.early_stopping(3, verbose=False)])
        return (
            reg_no_eval.booster_.model_to_string(),
            reg_no_eval.evals_result_,
            reg_es.booster_.model_to_string(),
            reg_es.best_iteration_,
            reg_es.best_score_,
            reg_es.evals_result_,
        )

    res_fast, res_py = _run_both_paths(monkeypatch, _run)
    assert res_fast == res_py


def test_cpp_loop_duplicate_valid_names_record_evaluation_parity(monkeypatch):
    X_tr, y_tr, X_va1, y_va1 = _make_regression_data(seed=51)
    _, _, X_va2, y_va2 = _make_regression_data(seed=52)
    params = {
        "objective": "regression",
        "metric": ["l2", "l1"],
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.1,
        "deterministic": True,
        "seed": 51,
        "num_threads": 2,
        "device": "cpu",
        "verbose": -1,
    }

    def _run():
        ds_tr = flc.Dataset(X_tr, label=y_tr)
        ds_va1 = flc.Dataset(X_va1, label=y_va1, reference=ds_tr)
        ds_va2 = flc.Dataset(X_va2, label=y_va2, reference=ds_tr)
        evals = {}
        bst = flc.train(
            params,
            ds_tr,
            num_boost_round=15,
            valid_sets=[ds_va1, ds_va2],
            valid_names=["dup", "dup"],
            callbacks=[flc.record_evaluation(evals)],
            keep_training_booster=True,
        )
        return bst, evals

    (bst_fast, evals_fast), (bst_py, evals_py) = _run_both_paths(monkeypatch, _run)
    _assert_models_equal(bst_fast, bst_py)
    assert evals_fast == evals_py
    # 15 iterations x 2 datasets sharing the same name = 30 interleaved entries per metric.
    assert len(evals_fast["dup"]["l2"]) == 30
    assert len(evals_fast["dup"]["l1"]) == 30


def test_cpp_loop_dart_with_early_stopping_parity(monkeypatch):
    X_tr, y_tr, X_va, y_va = _make_regression_data(seed=61)
    params = {
        "objective": "regression",
        "boosting": "dart",
        "metric": "l2",
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.2,
        "deterministic": True,
        "seed": 61,
        "num_threads": 2,
        "device": "cpu",
        "verbose": -1,
    }

    def _run():
        ds_tr = flc.Dataset(X_tr, label=y_tr)
        ds_va = flc.Dataset(X_va, label=y_va, reference=ds_tr)
        evals = {}
        es_cb = flc.early_stopping(stopping_rounds=2, verbose=False)
        bst = flc.train(
            params,
            ds_tr,
            num_boost_round=20,
            valid_sets=[ds_va],
            callbacks=[flc.record_evaluation(evals), es_cb],
            keep_training_booster=True,
        )
        return bst, evals, es_cb.enabled

    (bst_fast, evals_fast, enabled_fast), (bst_py, evals_py, enabled_py) = _run_both_paths(monkeypatch, _run)
    _assert_models_equal(bst_fast, bst_py)
    assert evals_fast == evals_py
    assert enabled_fast is False
    assert enabled_py is False
    assert bst_fast.current_iteration() == 20


def test_cpp_loop_train_and_valid_early_stopping_ignores_train_parity(monkeypatch):
    # Overfitting setup where train L2 keeps dropping monotonically while valid L2 degrades,
    # verifying train slots remain inactive and early stopping triggers on valid across multiple chunks.
    X_tr, y_tr, X_va, y_va = _make_regression_data(n_train=120, n_valid=80, n_features=8, seed=71)
    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 31,
        "min_data_in_leaf": 2,
        "learning_rate": 0.2,
        "deterministic": True,
        "seed": 71,
        "num_threads": 2,
        "device": "cpu",
        "verbose": -1,
    }

    def _run():
        ds_tr = flc.Dataset(X_tr, label=y_tr)
        ds_va = flc.Dataset(X_va, label=y_va, reference=ds_tr)
        evals = {}
        es_cb = flc.early_stopping(stopping_rounds=5, verbose=False)
        bst = flc.train(
            params,
            ds_tr,
            num_boost_round=100,
            valid_sets=[ds_tr, ds_va],
            valid_names=["train_custom", "valid_0"],
            callbacks=[flc.record_evaluation(evals), es_cb],
            keep_training_booster=True,
        )
        return bst, evals, es_cb

    (bst_fast, evals_fast, es_fast), (bst_py, evals_py, es_py) = _run_both_paths(monkeypatch, _run)
    _assert_models_equal(bst_fast, bst_py)
    assert evals_fast == evals_py
    assert bst_fast.current_iteration() < 100
    assert es_fast.best_iter == es_py.best_iter
    assert es_fast.evals_since_best == es_py.evals_since_best
    # Train metric kept improving while valid stopped.
    assert es_fast.evals_since_best[0] < es_fast.evals_since_best[1]


def test_next_log_eval_step_matches_reference_and_is_constant_time():
    def _ref(cur_step, init_iteration, total_iters, eval_freq, cbs):
        last_step = total_iters - 1
        if eval_freq <= 1:
            for s in range(cur_step, last_step):
                if any((init_iteration + s + 1) % cb.period == 0 for cb in cbs):
                    return s
            return last_step
        s = ((cur_step // eval_freq) + 1) * eval_freq - 1
        while s < last_step:
            if any((init_iteration + s + 1) % cb.period == 0 for cb in cbs):
                return s
            s += eval_freq
        return last_step

    for init_iteration in (0, 1, 2, 5):
        for eval_freq in (1, 2, 3, 4, 6):
            for periods in ((1,), (2,), (3,), (4,), (6,), (4, 6), (5, 7)):
                cbs = [flc.log_evaluation(period=p) for p in periods]
                total_iters = 37
                for cur_step in (0, 1, 2, 5, 11, 35, 36):
                    assert engine._next_log_eval_step(cur_step, init_iteration, total_iters, eval_freq, cbs) == _ref(
                        cur_step, init_iteration, total_iters, eval_freq, cbs
                    )

    # Non-matching congruence case: odd init_iteration, eval_freq=2, period=2 (gcd=2).
    # Must resolve in O(1) without scanning all remaining evaluations.
    cbs = [flc.log_evaluation(period=2)]
    assert (
        engine._next_log_eval_step(2, init_iteration=1, total_iters=10_000_000, eval_freq=2, active_log_cbs=cbs)
        == 9_999_999
    )


def test_cpp_loop_odd_init_iteration_eval_freq_log_period_parity_and_caching(monkeypatch):
    X_tr, y_tr, X_va, y_va = _make_regression_data(seed=83)
    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.1,
        "deterministic": True,
        "seed": 83,
        "num_threads": 2,
        "device": "cpu",
        "verbose": -1,
    }

    calls = 0
    orig_next_log = engine._next_log_eval_step

    def _counting_next_log(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_next_log(*args, **kwargs)

    # Force small chunks so the run spans many native chunks.
    monkeypatch.setattr(engine, "_CPP_LOOP_INIT_CHUNK", 4)
    monkeypatch.setattr(engine, "_CPP_LOOP_MAX_CHUNK", 4)
    monkeypatch.setattr(engine, "_next_log_eval_step", _counting_next_log)

    def _run():
        records = []

        class _CaptureLogger:
            def info(self, msg):
                records.append(("INFO", msg))

            def warning(self, msg):
                records.append(("WARNING", msg))

        previous_logger = (flc.basic._LOGGER, flc.basic._INFO_METHOD_NAME, flc.basic._WARNING_METHOD_NAME)
        flc.register_logger(_CaptureLogger())
        try:
            ds_tr = flc.Dataset(X_tr, label=y_tr, free_raw_data=False)
            ds_va = flc.Dataset(X_va, label=y_va, reference=ds_tr, free_raw_data=False)
            init_bst = flc.train(params, ds_tr, num_boost_round=1, keep_training_booster=True)
            assert init_bst.current_iteration() == 1
            evals = {}
            bst = flc.train(
                params,
                ds_tr,
                num_boost_round=25,
                valid_sets=[ds_va],
                valid_names=["val"],
                init_model=init_bst,
                callbacks=[flc.log_evaluation(period=2), flc.record_evaluation(evals)],
                eval_freq=2,
                keep_training_booster=True,
            )
            return bst, evals, records
        finally:
            flc.register_logger(*previous_logger)

    (bst_fast, evals_fast, logs_fast), (bst_py, evals_py, logs_py) = _run_both_paths(monkeypatch, _run)
    _assert_models_equal(bst_fast, bst_py)
    assert evals_fast == evals_py
    assert logs_fast == logs_py
    # Final iteration is 1 + 25 = 26 (even), so only the final evaluated step logs.
    assert len(logs_fast) == 1
    # Cached across all chunks: _next_log_eval_step should be computed only once for the entire loop.
    assert calls == 1
