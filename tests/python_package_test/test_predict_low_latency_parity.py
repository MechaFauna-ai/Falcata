# coding: utf-8
"""Parity and mutation-safety tests for low-latency CPU prediction paths."""

import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _InnerPredictor


def _make_dataset(seed: int, n: int, p: int, task: str):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p), dtype=np.float64)
    if task == "regression":
        y = X[:, 0] * 1.3 - X[:, 1] * 0.8 + rng.standard_normal(n) * 0.1
        params = {
            "objective": "regression",
            "device_type": "cpu",
            "num_leaves": 15,
            "seed": seed,
            "verbose": -1,
        }
    elif task == "binary":
        y = (X[:, 0] - 0.5 * X[:, 1] + rng.standard_normal(n) * 0.3 > 0).astype(np.float64)
        params = {
            "objective": "binary",
            "device_type": "cpu",
            "num_leaves": 15,
            "seed": seed,
            "verbose": -1,
        }
    elif task == "multiclass":
        y = rng.integers(0, 5, size=n)
        params = {
            "objective": "multiclass",
            "num_class": 5,
            "device_type": "cpu",
            "num_leaves": 15,
            "seed": seed,
            "verbose": -1,
        }
    else:
        raise ValueError(task)
    return X, y, params


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("raw_score", [False, True])
def test_batch_size_and_layout_bit_identical(task, dtype, raw_score):
    X_train, y_train, params = _make_dataset(101, 400, 16, task)
    bst = flc.train(params, flc.Dataset(X_train, label=y_train), num_boost_round=30)

    rng = np.random.default_rng(202)
    X_test = rng.standard_normal((1000, 16)).astype(dtype)
    inner = _InnerPredictor.from_booster(bst, pred_parameter={})
    ref_full = inner.predict(X_test, raw_score=raw_score)

    for n in (1, 2, 4, 8, 16, 32, 64, 1000):
        # C-contiguous
        Xc = np.ascontiguousarray(X_test[:n])
        got_c = bst.predict(Xc, raw_score=raw_score, device="cpu")
        np.testing.assert_array_equal(got_c, ref_full[:n])
        assert got_c.shape == ref_full[:n].shape
        assert got_c.dtype == np.float64

        # F-contiguous
        Xf = np.asfortranarray(X_test[:n])
        got_f = bst.predict(Xf, raw_score=raw_score, device="cpu")
        np.testing.assert_array_equal(got_f, ref_full[:n])

        # Non-contiguous strided slice
        X_strided = X_test[: 2 * n : 2] if 2 * n <= len(X_test) else X_test[::2]
        ref_strided = inner.predict(X_strided, raw_score=raw_score)
        got_s = bst.predict(X_strided, raw_score=raw_score, device="cpu")
        np.testing.assert_array_equal(got_s, ref_strided)


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_leaf_contrib_and_iteration_windows_bit_identical(task):
    X_train, y_train, params = _make_dataset(303, 300, 12, task)
    bst = flc.train(params, flc.Dataset(X_train, label=y_train), num_boost_round=25)
    X_test = np.ascontiguousarray(X_train[:32])
    inner = _InnerPredictor.from_booster(bst, pred_parameter={})

    for n in (1, 8, 32):
        Xn = np.ascontiguousarray(X_test[:n])
        # pred_leaf
        np.testing.assert_array_equal(
            bst.predict(Xn, pred_leaf=True, device="cpu"),
            inner.predict(Xn, pred_leaf=True),
        )
        # pred_contrib
        np.testing.assert_array_equal(
            bst.predict(Xn, pred_contrib=True, device="cpu"),
            inner.predict(Xn, pred_contrib=True),
        )
        # start_iteration / num_iteration windows
        for start_iter, num_iter in ((0, 10), (5, 10), (5, -1), (0, -1)):
            np.testing.assert_array_equal(
                bst.predict(Xn, start_iteration=start_iter, num_iteration=num_iter, device="cpu"),
                inner.predict(Xn, start_iteration=start_iter, num_iteration=num_iter),
            )
            np.testing.assert_array_equal(
                bst.predict(
                    Xn,
                    start_iteration=start_iter,
                    num_iteration=num_iter,
                    raw_score=True,
                    device="cpu",
                ),
                inner.predict(
                    Xn,
                    start_iteration=start_iter,
                    num_iteration=num_iter,
                    raw_score=True,
                ),
            )

    # best_iteration respected when num_iteration=None and start_iteration <= 0
    bst.best_iteration = 7
    for n in (1, 8):
        Xn = np.ascontiguousarray(X_test[:n])
        np.testing.assert_array_equal(
            bst.predict(Xn, device="cpu"),
            inner.predict(Xn, num_iteration=7),
        )
        # start_iteration > 0 ignores best_iteration
        np.testing.assert_array_equal(
            bst.predict(Xn, start_iteration=3, device="cpu"),
            inner.predict(Xn, start_iteration=3, num_iteration=-1),
        )


def test_mutations_invalidate_cached_state():
    X_train, y_train, params = _make_dataset(404, 250, 10, "binary")
    dtrain = flc.Dataset(X_train, label=y_train)
    bst = flc.Booster(params, dtrain)
    X1 = np.ascontiguousarray(X_train[:1])
    X8 = np.ascontiguousarray(X_train[:8])

    # Mid-training update() + single-row and batch predict() at each round
    preds_by_round = []
    for _ in range(8):
        bst.update()
        p1 = bst.predict(X1, device="cpu")
        p8 = bst.predict(X8, device="cpu")
        ref = _InnerPredictor.from_booster(bst, pred_parameter={}).predict(X1)
        np.testing.assert_array_equal(p1, ref)
        np.testing.assert_array_equal(p1, p8[:1])
        preds_by_round.append(p1.copy())
    # Predictions must actually change as trees are added
    assert not np.array_equal(preds_by_round[0], preds_by_round[-1])

    # rollback_one_iter() must immediately revert predictions
    bst.rollback_one_iter()
    p1_after_rb = bst.predict(X1, device="cpu")
    np.testing.assert_array_equal(p1_after_rb, preds_by_round[-2])
    np.testing.assert_array_equal(p1_after_rb, bst.predict(X8, device="cpu")[:1])

    # reset_parameter() changing sigmoid must update single-row predictions
    p1_before_reset = bst.predict(X1, device="cpu")
    bst.reset_parameter({"sigmoid": 2.0})
    p1_after_reset = bst.predict(X1, device="cpu")
    np.testing.assert_array_equal(p1_after_reset, _InnerPredictor.from_booster(bst, pred_parameter={}).predict(X1))
    assert not np.array_equal(p1_before_reset, p1_after_reset)

    # refit() produces a valid independent booster
    refitted = bst.refit(X_train, y_train, decay_rate=0.5)
    np.testing.assert_array_equal(
        refitted.predict(X1, device="cpu"),
        _InnerPredictor.from_booster(refitted, pred_parameter={}).predict(X1),
    )

    # Replacing handle with a multiclass model via model_from_string updates num_class cleanly
    X_mc, y_mc, params_mc = _make_dataset(505, 250, 10, "multiclass")
    bst_mc = flc.train(params_mc, flc.Dataset(X_mc, label=y_mc), num_boost_round=6)
    bst_copy = flc.Booster(model_str=bst.model_to_string())
    assert bst_copy.predict(X1, device="cpu").shape == (1,)
    bst_copy.model_from_string(bst_mc.model_to_string())
    got_mc1 = bst_copy.predict(X1, device="cpu")
    assert got_mc1.shape == (1, 5)
    np.testing.assert_array_equal(got_mc1, bst_mc.predict(X1, device="cpu"))

    # Pickle round-trip preserves exact single-row and batch predictions
    for model in (bst, bst_mc):
        restored = pickle.loads(pickle.dumps(model))
        for X_in in (X1, X8):
            np.testing.assert_array_equal(
                restored.predict(X_in, device="cpu"),
                model.predict(X_in, device="cpu"),
            )


def test_edge_cases_early_stop_zero_threshold_and_fallback_dtypes():
    # Near-zero split threshold + sub-threshold inputs
    rng = np.random.default_rng(606)
    X = rng.standard_normal((200, 6), dtype=np.float64)
    X[:100, 0] = 0.0
    X[100:, 0] = 1.0
    y = (X[:, 0] > 0.0).astype(np.float64)
    bst = flc.train(
        {
            "objective": "binary",
            "device_type": "cpu",
            "num_leaves": 7,
            "seed": 606,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=15,
    )
    X_tiny = np.array(
        [
            [1e-36, 0.0, -1e-36, np.nan, 0.5, -0.5],
            [-1e-36, 1e-36, 0.0, 0.1, np.nan, 0.2],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, -1.0, 2.0, -2.0, 0.5, -0.5],
        ],
        dtype=np.float64,
    )
    inner = _InnerPredictor.from_booster(bst, pred_parameter={})
    ref = inner.predict(X_tiny)
    np.testing.assert_array_equal(bst.predict(X_tiny, device="cpu"), ref)
    for i in range(len(X_tiny)):
        np.testing.assert_array_equal(bst.predict(X_tiny[i : i + 1], device="cpu"), ref[i : i + 1])

    # pred_early_stop=True on single row and small batch
    inner_es = _InnerPredictor.from_booster(
        bst,
        pred_parameter={
            "pred_early_stop": True,
            "pred_early_stop_freq": 2,
            "pred_early_stop_margin": 1.0,
        },
    )
    for n in (1, 4):
        Xn = np.ascontiguousarray(X_tiny[:n])
        np.testing.assert_array_equal(
            bst.predict(
                Xn,
                device="cpu",
                pred_early_stop=True,
                pred_early_stop_freq=2,
                pred_early_stop_margin=1.0,
            ),
            inner_es.predict(Xn),
        )

    # Non-native endianness, read-only buffer, and integer dtype fall back / work cleanly
    X_ro = X_tiny.copy()
    X_ro.setflags(write=False)
    np.testing.assert_array_equal(bst.predict(X_ro, device="cpu"), ref)
    np.testing.assert_array_equal(bst.predict(X_ro[:1], device="cpu"), ref[:1])
    X_be = X_tiny.astype(">f8")
    np.testing.assert_array_equal(bst.predict(X_be, device="cpu"), ref)
    X_i32 = np.ones((4, 6), dtype=np.int32)
    np.testing.assert_array_equal(bst.predict(X_i32, device="cpu"), inner.predict(X_i32))


def test_no_zero_threshold_sanitize_shortcut_bit_identical():
    # Train strictly away from zero so all split thresholds satisfy |threshold| >> kZeroThreshold
    # (triggering the need_sanitize=False zero-copy float64 path).
    rng = np.random.default_rng(808)
    X_pos = rng.uniform(5.0, 10.0, size=(150, 6))
    X_neg = rng.uniform(-10.0, -5.0, size=(150, 6))
    X_tr = np.vstack([X_pos, X_neg])
    y_tr = (X_tr[:, 0] > 0.0).astype(np.float64) + 0.1 * X_tr[:, 1]
    bst = flc.train(
        {
            "objective": "regression",
            "device_type": "cpu",
            "num_leaves": 15,
            "seed": 808,
            "verbose": -1,
        },
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=20,
    )
    X_sub = np.array(
        [
            [1e-36, -1e-36, 7.0, -7.0, 1e-36, -1e-36],
            [-1e-36, 1e-36, -8.0, 8.0, -1e-36, 1e-36],
            [6.0, 1e-36, -6.0, -1e-36, 5.5, -5.5],
            [-6.0, -1e-36, 6.0, 1e-36, -5.5, 5.5],
            [1e-36, 1e-36, 1e-36, 1e-36, 1e-36, 1e-36],
            [-1e-36, -1e-36, -1e-36, -1e-36, -1e-36, -1e-36],
            [8.0, -8.0, 9.0, -9.0, 1e-36, 0.0],
            [-8.0, 8.0, -9.0, 9.0, 0.0, -1e-36],
        ],
        dtype=np.float64,
    )
    X_zero = np.where(np.abs(X_sub) <= 1e-35, 0.0, X_sub)
    for raw_score in (False, True):
        ref_zero = bst.predict(X_zero, raw_score=raw_score, device="cpu")
        for n in (1, 2, 8):
            np.testing.assert_array_equal(
                bst.predict(np.ascontiguousarray(X_sub[:n]), raw_score=raw_score, device="cpu"),
                ref_zero[:n],
            )


def test_concurrent_single_row_and_small_batch_predict():
    X_train, y_train, params = _make_dataset(707, 300, 12, "multiclass")
    bst = flc.train(params, flc.Dataset(X_train, label=y_train), num_boost_round=20)
    X_test = np.ascontiguousarray(X_train[:32])
    ref_full = _InnerPredictor.from_booster(bst, pred_parameter={}).predict(X_test)
    ref_by_iter = {
        k: _InnerPredictor.from_booster(bst, pred_parameter={}).predict(X_test, num_iteration=k) for k in (5, 10, 20)
    }

    def _worker(idx: int):
        row = np.ascontiguousarray(X_test[idx : idx + 1])
        p1 = bst.predict(row, device="cpu")
        np.testing.assert_array_equal(p1, ref_full[idx : idx + 1])
        num_iter = (5, 10, 20)[idx % 3]
        p1_iter = bst.predict(row, num_iteration=num_iter, device="cpu")
        np.testing.assert_array_equal(p1_iter, ref_by_iter[num_iter][idx : idx + 1])
        p4 = bst.predict(np.ascontiguousarray(X_test[idx : idx + 4]), device="cpu")
        np.testing.assert_array_equal(p4, ref_full[idx : idx + 4])

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(28)))


def test_fast_config_cache_reuse_bounds_and_invalidation():
    X_train, y_train, params = _make_dataset(909, 250, 10, "binary")
    bst = flc.train(params, flc.Dataset(X_train, label=y_train), num_boost_round=12)
    X1 = np.ascontiguousarray(X_train[:1])
    X10 = np.ascontiguousarray(X_train[:10])
    X50 = np.ascontiguousarray(X_train[:50])

    # Different batch sizes with the same layout/dtype/params share one cached FastConfig
    assert len(bst._fast_predict_cache) == 0
    p1 = bst.predict(X1, device="cpu")
    assert len(bst._fast_predict_cache) == 1
    p10 = bst.predict(X10, device="cpu")
    p50 = bst.predict(X50, device="cpu")
    assert len(bst._fast_predict_cache) == 1
    np.testing.assert_array_equal(p1, p10[:1])
    np.testing.assert_array_equal(p10, p50[:10])

    # Cache stays bounded when queried with >8 distinct configurations
    for k in range(1, 13):
        got = bst.predict(X1, num_iteration=k, device="cpu")
        ref = _InnerPredictor.from_booster(bst, pred_parameter={}).predict(X1, num_iteration=k)
        np.testing.assert_array_equal(got, ref)
    assert len(bst._fast_predict_cache) <= 8

    # set_leaf_output invalidates cached FastConfig and updates predictions immediately
    before_leaf = bst.predict(X10, raw_score=True, device="cpu")
    bst.set_leaf_output(0, 0, bst.get_leaf_output(0, 0) + 5.0)
    assert len(bst._fast_predict_cache) == 0
    after_leaf = bst.predict(X10, raw_score=True, device="cpu")
    assert not np.array_equal(before_leaf, after_leaf)
    np.testing.assert_array_equal(
        after_leaf, _InnerPredictor.from_booster(bst, pred_parameter={}).predict(X10, raw_score=True)
    )

    # shuffle_models invalidates cached FastConfig
    bst.shuffle_models(0, 6)
    assert len(bst._fast_predict_cache) == 0
    np.testing.assert_array_equal(
        bst.predict(X10, raw_score=True, device="cpu"),
        _InnerPredictor.from_booster(bst, pred_parameter={}).predict(X10, raw_score=True),
    )

    # free_dataset (on a training booster) and model_from_binary invalidate cached FastConfig
    train_bst = flc.train(params, flc.Dataset(X_train, label=y_train), num_boost_round=6, keep_training_booster=True)
    train_bst.predict(X1, device="cpu")
    assert len(train_bst._fast_predict_cache) == 1
    train_bst.free_dataset()
    assert len(train_bst._fast_predict_cache) == 0
    np.testing.assert_array_equal(
        train_bst.predict(X10, device="cpu"),
        _InnerPredictor.from_booster(train_bst, pred_parameter={}).predict(X10),
    )

    payload = bst.model_to_binary()
    bst.predict(X1, device="cpu")
    assert len(bst._fast_predict_cache) >= 1
    bst.model_from_binary(payload)
    assert len(bst._fast_predict_cache) == 0
    np.testing.assert_array_equal(
        bst.predict(X10, device="cpu"),
        _InnerPredictor.from_booster(bst, pred_parameter={}).predict(X10),
    )

    # _replace_model_handle holds _fast_predict_lock across cache clear + handle swap
    old_handle_before_swap = bst._handle
    assert bst._fast_predict_cache
    bst.model_from_string(bst.model_to_string())
    assert bst._handle != old_handle_before_swap
    assert len(bst._fast_predict_cache) == 0
    np.testing.assert_array_equal(
        bst.predict(X10, device="cpu"),
        _InnerPredictor.from_booster(bst, pred_parameter={}).predict(X10),
    )


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_zero_row_dense_predict_shapes_and_parity(task, dtype):
    X_train, y_train, params = _make_dataset(910, 200, 8, task)
    bst = flc.train(params, flc.Dataset(X_train, label=y_train), num_boost_round=6)
    X0 = np.empty((0, 8), dtype=dtype)
    inner = _InnerPredictor.from_booster(bst, pred_parameter={})

    for kwargs in (
        {},
        {"raw_score": True},
        {"pred_contrib": True},
        {"pred_leaf": True},
    ):
        got = bst.predict(X0, device="cpu", **kwargs)
        ref = inner.predict(X0, **kwargs)
        assert got.shape == ref.shape
        assert got.dtype == ref.dtype
        np.testing.assert_array_equal(got, ref)
