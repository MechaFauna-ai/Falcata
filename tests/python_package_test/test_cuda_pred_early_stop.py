"""Comprehensive tests for native GPU pred_early_stop with exact CPU parity."""

import itertools

import numpy as np
import pytest

import falcata as flc
from falcata import basic

_NO_CUDA_PREDICTOR = "the CUDA predictor needs a CUDA build and a GPU"


@pytest.fixture
def cuda_predictor():
    if not basic._cuda_predictor_usable():
        pytest.skip(_NO_CUDA_PREDICTOR)


requires_cuda = pytest.mark.usefixtures("cuda_predictor")


def _make_features(rng, n, d, *, nan_frac=0.05, zero_frac=0.05, categorical=()):
    X = rng.normal(size=(n, d))
    X[rng.random((n, d)) < zero_frac] = 0.0
    X[rng.random((n, d)) < nan_frac] = np.nan
    for c in categorical:
        X[:, c] = rng.integers(0, 20, size=n)
        X[rng.random(n) < 0.05, c] = np.nan
    return X


def _base_params(**extra):
    params = {
        "verbose": -1,
        "device_type": "cpu",
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.25,
        "seed": 17,
        "deterministic": True,
        "num_threads": 4,
    }
    params.update(extra)
    return params


def _assert_early_stop_parity(booster, X, *, freq, margin, start_iteration=0, num_iteration=-1, check_triggered=False):
    es_kw = {
        "pred_early_stop": True,
        "pred_early_stop_freq": freq,
        "pred_early_stop_margin": margin,
        "start_iteration": start_iteration,
        "num_iteration": num_iteration,
    }
    cpu_raw = booster.predict(X, device="cpu", raw_score=True, **es_kw)
    cpu_norm = booster.predict(X, device="cpu", raw_score=False, **es_kw)

    # deterministic=True: exact bit-parity for both raw_score and normal
    gpu_raw_det = booster.predict(X, device="cuda", raw_score=True, deterministic=True, **es_kw)
    gpu_norm_det = booster.predict(X, device="cuda", raw_score=False, deterministic=True, **es_kw)
    np.testing.assert_array_equal(gpu_raw_det, cpu_raw)
    np.testing.assert_array_equal(gpu_norm_det, cpu_norm)

    # deterministic=False: exact bit-parity for raw_score when early-stop is active (in-order accumulation);
    # when freq > effective num_iteration, pairwise summation is used and matches up to FP rounding.
    gpu_raw_fast = booster.predict(X, device="cuda", raw_score=True, deterministic=False, **es_kw)
    gpu_norm_fast = booster.predict(X, device="cuda", raw_score=False, deterministic=False, **es_kw)

    total = booster.current_iteration()
    start = min(max(start_iteration, 0), total)
    eff_iters = total - start if num_iteration <= 0 else min(total - start, num_iteration)
    if 0 < freq <= eff_iters:
        np.testing.assert_array_equal(gpu_raw_fast, cpu_raw)
    else:
        np.testing.assert_allclose(
            gpu_raw_fast, cpu_raw, rtol=1e-12, atol=1e-12 * (1.0 + float(np.max(np.abs(cpu_raw), initial=0.0)))
        )
    np.testing.assert_allclose(gpu_norm_fast, cpu_norm, rtol=1e-12, atol=1e-13)

    if check_triggered:
        full_raw = booster.predict(
            X, device="cpu", raw_score=True, start_iteration=start_iteration, num_iteration=num_iteration
        )
        assert not np.array_equal(cpu_raw, full_raw), "Expected early stopping to trigger on at least one row"


@requires_cuda
def test_binary_early_stop_comprehensive():
    rng = np.random.default_rng(101)
    X_tr = _make_features(rng, 1500, 16)
    y_tr = (X_tr[:, 0] + 0.8 * np.nan_to_num(X_tr[:, 1]) - 0.5 * np.nan_to_num(X_tr[:, 2]) > 0).astype(float)
    booster = flc.train(_base_params(objective="binary"), flc.Dataset(X_tr, y_tr), num_boost_round=40)

    X_te = _make_features(rng, 600, 16)
    # Test dtype x memory order
    for dtype, order in itertools.product((np.float32, np.float64), ("C", "F")):
        arr = np.array(X_te, dtype=dtype, order=order)
        _assert_early_stop_parity(booster, arr, freq=5, margin=1.5, check_triggered=True)

    # Edge cases for freq & margin
    X32 = X_te.astype(np.float32)
    for freq in (1, 5, 10, 40, 100):
        for margin in (0.0, 1.0, 1e9):
            _assert_early_stop_parity(
                booster,
                X32,
                freq=freq,
                margin=margin,
                check_triggered=(freq < 40 and margin <= 1.0),
            )

    # start_iteration > 0 and partial num_iteration
    _assert_early_stop_parity(booster, X32, freq=3, margin=0.8, start_iteration=7, num_iteration=25)
    _assert_early_stop_parity(booster, X32, freq=50, margin=0.5, start_iteration=10, num_iteration=15)

    # Single row, small batches, large batch (>10k rows)
    for n in (1, 2, 7, 31, 32, 33, 12000):
        Xb = _make_features(rng, n, 16).astype(np.float32)
        _assert_early_stop_parity(booster, Xb, freq=4, margin=1.5)


@requires_cuda
@pytest.mark.parametrize(("objective", "num_class"), [("multiclass", 3), ("multiclass", 10), ("multiclassova", 5)])
def test_small_k_multiclass_early_stop(objective, num_class):
    rng = np.random.default_rng(200 + num_class)
    X_tr = _make_features(rng, 1800, 14, categorical=(2, 5))
    score = np.nan_to_num(X_tr[:, 0]) + 0.5 * np.nan_to_num(X_tr[:, 1]) + 0.1 * np.nan_to_num(X_tr[:, 2])
    qs = np.quantile(score, np.linspace(0, 1, num_class + 1)[1:-1])
    y_tr = np.digitize(score, qs).astype(float)
    params = _base_params(objective=objective, num_class=num_class, max_cat_to_onehot=2)
    booster = flc.train(params, flc.Dataset(X_tr, y_tr, categorical_feature=[2, 5]), num_boost_round=30)

    X_te = _make_features(rng, 400, 14, categorical=(2, 5))
    for dtype in (np.float32, np.float64):
        arr = X_te.astype(dtype)
        _assert_early_stop_parity(booster, arr, freq=1, margin=0.0, check_triggered=True)
        _assert_early_stop_parity(booster, arr, freq=5, margin=1.0, check_triggered=True)
        _assert_early_stop_parity(booster, arr, freq=10, margin=1e9)
        _assert_early_stop_parity(booster, arr, freq=50, margin=0.5)
        _assert_early_stop_parity(booster, arr, freq=4, margin=0.8, start_iteration=5, num_iteration=20)
        _assert_early_stop_parity(booster, arr[:1], freq=3, margin=0.5)
    # Large batch (>10k rows) exercises kThreadRow for small K (<= 8) and kTile for K=10
    X_big = _make_features(rng, 12000, 14, categorical=(2, 5)).astype(np.float32)
    _assert_early_stop_parity(booster, X_big, freq=4, margin=1.0, check_triggered=True)


@requires_cuda
@pytest.mark.parametrize(("objective", "num_class"), [("multiclass", 40), ("multiclass", 70), ("multiclassova", 40)])
def test_large_k_multiclass_warp_row_fallback(objective, num_class):
    """K > 32 exercises PredictWarpRowEarlyStopKernel (PER_LANE=2 for K=40, PER_LANE=4 for K=70)."""
    rng = np.random.default_rng(300 + num_class)
    n_tr = num_class * 25
    X_tr = _make_features(rng, n_tr, 10, nan_frac=0.02, zero_frac=0.02)
    y_tr = np.arange(n_tr) % num_class
    # Give a strong class signal in col 0 so margins grow quickly and early stop triggers
    X_tr[:, 0] = y_tr.astype(float) + 0.1 * rng.normal(size=n_tr)
    params = _base_params(
        objective=objective,
        num_class=num_class,
        num_leaves=7,
        min_data_in_leaf=3,
        learning_rate=0.3,
    )
    booster = flc.train(params, flc.Dataset(X_tr, y_tr), num_boost_round=20)

    X_te = _make_features(rng, 250, 10, nan_frac=0.05)
    X_te[:, 0] = rng.integers(0, num_class, size=250).astype(float) + 0.1 * rng.normal(size=250)
    for dtype in (np.float32, np.float64):
        arr = X_te.astype(dtype)
        _assert_early_stop_parity(booster, arr, freq=1, margin=0.0, check_triggered=True)
        _assert_early_stop_parity(booster, arr, freq=5, margin=1.5, check_triggered=True)
        _assert_early_stop_parity(booster, arr, freq=10, margin=1e9)
        _assert_early_stop_parity(booster, arr, freq=25, margin=0.5)
        _assert_early_stop_parity(booster, arr, freq=3, margin=1.0, start_iteration=4, num_iteration=12)
        _assert_early_stop_parity(booster, arr[:1], freq=2, margin=0.5)


@requires_cuda
def test_ranking_early_stop():
    rng = np.random.default_rng(404)
    n_groups = 60
    group_size = 20
    n_tr = n_groups * group_size
    X_tr = _make_features(rng, n_tr, 12)
    y_tr = np.clip(np.round(np.nan_to_num(X_tr[:, 0]) + 2.0), 0, 4).astype(int)
    ds = flc.Dataset(X_tr, y_tr, group=[group_size] * n_groups)
    booster = flc.train(_base_params(objective="lambdarank"), ds, num_boost_round=30)

    X_te = _make_features(rng, 300, 12).astype(np.float32)
    _assert_early_stop_parity(booster, X_te, freq=4, margin=1.0, check_triggered=True)
    _assert_early_stop_parity(booster, X_te, freq=1, margin=0.0, check_triggered=True)
    _assert_early_stop_parity(booster, X_te, freq=10, margin=1e9)
    _assert_early_stop_parity(booster, X_te, freq=40, margin=0.5)


@requires_cuda
@pytest.mark.parametrize("num_class", [4, 16])
def test_vector_leaf_early_stop_noop(num_class):
    """Vector-leaf multi_regression models treat pred_early_stop=True as a no-op with exact CPU parity."""
    rng = np.random.default_rng(500 + num_class)
    n_tr = max(600, num_class * 15)
    X_tr = _make_features(rng, n_tr, 10, nan_frac=0.05).astype(np.float32)
    labels = rng.normal(size=(n_tr, num_class)).astype(np.float32)
    labels[:, 0] += np.nan_to_num(X_tr[:, 0])
    params = _base_params(
        device_type="cuda",
        objective="multi_regression",
        metric="multi_rmse",
        num_class=num_class,
        tree_mode="vector_leaf",
        num_leaves=15,
        min_data_in_leaf=5,
        learning_rate=0.3,
    )
    booster = flc.train(params, flc.Dataset(X_tr, label=labels), num_boost_round=15)

    X_te = _make_features(rng, 200, 10, nan_frac=0.05)
    for dtype in (np.float32, np.float64):
        arr = X_te.astype(dtype)
        for raw_score in (True, False):
            cpu = booster.predict(
                arr,
                device="cpu",
                raw_score=raw_score,
                pred_early_stop=True,
                pred_early_stop_freq=3,
                pred_early_stop_margin=0.0,
            )
            gpu = booster.predict(
                arr,
                device="cuda",
                raw_score=raw_score,
                deterministic=True,
                pred_early_stop=True,
                pred_early_stop_freq=3,
                pred_early_stop_margin=0.0,
            )
            np.testing.assert_array_equal(gpu, cpu)


@requires_cuda
def test_linear_tree_early_stop():
    rng = np.random.default_rng(606)
    X_tr = _make_features(rng, 1200, 10, nan_frac=0.0)
    y_bin = (X_tr[:, 0] + 0.5 * X_tr[:, 1] > 0).astype(float)
    y_mc = np.digitize(X_tr[:, 0] + 0.5 * X_tr[:, 1], [-0.7, 0.0, 0.7]).astype(float)

    bst_bin = flc.train(
        _base_params(objective="binary", linear_tree=True), flc.Dataset(X_tr, y_bin), num_boost_round=25
    )
    bst_mc = flc.train(
        _base_params(objective="multiclass", num_class=4, linear_tree=True),
        flc.Dataset(X_tr, y_mc),
        num_boost_round=25,
    )

    X_te = _make_features(rng, 300, 10, nan_frac=0.08)
    for bst in (bst_bin, bst_mc):
        for dtype in (np.float32, np.float64):
            arr = X_te.astype(dtype)
            _assert_early_stop_parity(bst, arr, freq=4, margin=1.0, check_triggered=True)
            _assert_early_stop_parity(bst, arr, freq=1, margin=0.0, check_triggered=True)
            _assert_early_stop_parity(bst, arr, freq=50, margin=0.5)


@requires_cuda
def test_noop_objectives_and_predict_types():
    """Regression, RF, custom objective, pred_leaf, and pred_contrib treat pred_early_stop=True as no-op (not fatal)."""
    rng = np.random.default_rng(707)
    X = _make_features(rng, 800, 10).astype(np.float32)
    y_reg = np.nan_to_num(X[:, 0]) + 0.5 * np.nan_to_num(X[:, 1])
    y_bin = (y_reg > 0).astype(float)

    bst_reg = flc.train(_base_params(objective="regression"), flc.Dataset(X, y_reg), num_boost_round=15)
    bst_rf_reg = flc.train(
        _base_params(objective="regression", boosting="rf", bagging_fraction=0.6, bagging_freq=1),
        flc.Dataset(X, y_reg),
        num_boost_round=15,
    )
    # keep_training_booster=True preserves the live RF instance (RF::NeedAccuratePrediction() == true)
    bst_rf_live = flc.train(
        _base_params(objective="binary", boosting="rf", bagging_fraction=0.6, bagging_freq=1),
        flc.Dataset(X, y_bin),
        num_boost_round=15,
        keep_training_booster=True,
    )
    # Default cloned RF with binary objective keeps average_output_=true on a GBDT instance: matches CPU parity
    bst_rf_cloned = flc.train(
        _base_params(objective="binary", boosting="rf", bagging_fraction=0.6, bagging_freq=1),
        flc.Dataset(X, y_bin),
        num_boost_round=15,
    )

    def custom_obj(preds, train_data):
        labels = train_data.get_label()
        grad = preds - labels
        hess = np.ones_like(preds)
        return grad, hess

    bst_custom = flc.train(_base_params(objective=custom_obj), flc.Dataset(X, y_reg), num_boost_round=15)
    bst_bin = flc.train(_base_params(objective="binary"), flc.Dataset(X, y_bin), num_boost_round=15)

    X_te = X[:200]
    for bst in (bst_reg, bst_rf_reg, bst_rf_live, bst_custom):
        # Must not fail, even with invalid freq/margin since NeedAccuratePrediction() is True (matches CPU)
        for kw in (
            {"pred_early_stop": True, "pred_early_stop_freq": 2, "pred_early_stop_margin": 0.0},
            {"pred_early_stop": True, "pred_early_stop_freq": 0, "pred_early_stop_margin": -5.0},
        ):
            cpu = bst.predict(X_te, device="cpu", **kw)
            gpu = bst.predict(X_te, device="cuda", deterministic=True, **kw)
            np.testing.assert_array_equal(gpu, cpu)
    _assert_early_stop_parity(bst_rf_cloned, X_te, freq=3, margin=0.1)

    # pred_leaf and pred_contrib on a binary model with pred_early_stop=True
    for extra in ({"pred_leaf": True}, {"pred_contrib": True}):
        kw = {"pred_early_stop": True, "pred_early_stop_freq": 3, "pred_early_stop_margin": 0.1, **extra}
        cpu = bst_bin.predict(X_te[:64], device="cpu", **kw)
        gpu = bst_bin.predict(X_te[:64], device="cuda", deterministic=True, **kw)
        np.testing.assert_array_equal(gpu, cpu)
        # Invalid freq/margin on binary model raises identically on CPU and CUDA even for pred_leaf/pred_contrib
        for bad_kw in (
            {"pred_early_stop": True, "pred_early_stop_freq": 0, **extra},
            {"pred_early_stop": True, "pred_early_stop_margin": -1.0, **extra},
        ):
            for device in ("cpu", "cuda"):
                with pytest.raises(flc.basic.FalcataError, match="Check failed"):
                    bst_bin.predict(X_te[:8], device=device, **bad_kw)


@requires_cuda
def test_predict_many_with_early_stop():
    rng = np.random.default_rng(808)
    X_tr = _make_features(rng, 1000, 10)
    y_reg = np.nan_to_num(X_tr[:, 0]) + np.nan_to_num(X_tr[:, 1])
    y_bin = (y_reg > 0).astype(float)
    y_mc = np.digitize(y_reg, [-0.6, 0.0, 0.6]).astype(float)

    bst_reg = flc.train(_base_params(objective="regression"), flc.Dataset(X_tr, y_reg), num_boost_round=20)
    bst_bin = flc.train(_base_params(objective="binary"), flc.Dataset(X_tr, y_bin), num_boost_round=20)
    bst_mc = flc.train(_base_params(objective="multiclass", num_class=4), flc.Dataset(X_tr, y_mc), num_boost_round=20)
    bst_lin = flc.train(
        _base_params(objective="binary", linear_tree=True), flc.Dataset(np.nan_to_num(X_tr), y_bin), num_boost_round=20
    )

    X_te = _make_features(rng, 200, 10).astype(np.float32)
    boosters = [bst_reg, bst_bin, bst_mc, bst_lin, bst_bin]
    inputs = [X_te, X_te, X_te[:120], X_te[:80], X_te[:50]]
    starts = [0, 0, 2, 0, 5]
    nums = [-1, -1, 15, -1, 10]
    es_kw = {"pred_early_stop": True, "pred_early_stop_freq": 4, "pred_early_stop_margin": 0.8}

    for raw_score, det in itertools.product((True, False), (True, False)):
        got = flc.predict_many(
            boosters,
            inputs,
            start_iteration=starts,
            num_iteration=nums,
            raw_score=raw_score,
            deterministic=det,
            **es_kw,
        )
        for b, inp, st, num, res in zip(boosters, inputs, starts, nums, got, strict=True):
            ref = b.predict(
                inp,
                device="cuda",
                start_iteration=st,
                num_iteration=num,
                raw_score=raw_score,
                deterministic=det,
                **es_kw,
            )
            np.testing.assert_array_equal(res, ref)
            if det:
                cpu = b.predict(inp, device="cpu", start_iteration=st, num_iteration=num, raw_score=raw_score, **es_kw)
                np.testing.assert_array_equal(res, cpu)


@requires_cuda
def test_auto_device_routing_with_early_stop(monkeypatch):
    rng = np.random.default_rng(909)
    X = _make_features(rng, 1000, 12).astype(np.float32)
    y = (np.nan_to_num(X[:, 0]) > 0).astype(float)
    booster = flc.train(_base_params(device_type="cuda", objective="binary"), flc.Dataset(X, y), num_boost_round=30)
    es_kw = {"pred_early_stop": True, "pred_early_stop_freq": 5, "pred_early_stop_margin": 1.0}
    cpu_ref = booster.predict(X, device="cpu", **es_kw)

    monkeypatch.setitem(basic._AUTO_CUDA_COST, "margin", 0.0)
    booster.cuda_predict_stats = None
    auto_gpu = booster.predict(X, **es_kw)
    assert booster.cuda_predict_stats is not None
    assert booster._last_auto_predict["device"] == "cuda"
    np.testing.assert_array_equal(auto_gpu, cpu_ref)

    monkeypatch.setitem(basic._AUTO_CUDA_COST, "margin", float("inf"))
    booster.cuda_predict_stats = None
    auto_cpu = booster.predict(X, **es_kw)
    assert booster.cuda_predict_stats is None
    assert booster._last_auto_predict["device"] == "cpu"
    np.testing.assert_array_equal(auto_cpu, cpu_ref)


@requires_cuda
def test_wide_features_unstaged_early_stop():
    """Wide feature matrix that exceeds SMEM staging budget exercises STAGE=false."""
    rng = np.random.default_rng(1010)
    X_tr = rng.normal(size=(400, 3000)).astype(np.float64)
    y_tr = (X_tr[:, 0] + X_tr[:, 1500] > 0).astype(float)
    booster = flc.train(_base_params(objective="binary", num_leaves=7), flc.Dataset(X_tr, y_tr), num_boost_round=25)
    X_te = rng.normal(size=(64, 3000)).astype(np.float64)
    _assert_early_stop_parity(booster, X_te, freq=5, margin=0.8, check_triggered=True)


@requires_cuda
def test_tile_static_plus_dynamic_smem_boundary():
    """Regression test: K=1, f32, num_row=8, freq=10, 800 trees, F=3044 lands in the (48 KiB - 144 B, 48 KiB] window."""
    rng = np.random.default_rng(1111)
    n_cols = 3044
    X_tr = rng.normal(size=(64, n_cols)).astype(np.float32)
    y_tr = (X_tr[:, 0] - X_tr[:, n_cols - 1] > 0).astype(float)
    booster = flc.train(
        _base_params(
            objective="binary",
            num_leaves=4,
            min_data_in_leaf=2,
            learning_rate=0.05,
            feature_fraction=0.1,
        ),
        flc.Dataset(X_tr, y_tr),
        num_boost_round=800,
    )
    X_te = rng.normal(size=(8, n_cols)).astype(np.float32)
    _assert_early_stop_parity(booster, X_te, freq=10, margin=5.0, check_triggered=True)
    _assert_early_stop_parity(booster, X_te, freq=10, margin=1e9)
