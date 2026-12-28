"""Tests for shared fit_many primitive (CPU & CUDA): determinism, masks, weights, permutations, OOB ES, streaming."""

import os

import numpy as np
import pytest

import falcata as flc

HAS_CUDA = os.environ.get("TASK") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("learner", ["gbdt", "rf", "extra_trees"])
def test_fit_many_standalone_batch_invariance(device: str, learner: str) -> None:
    """Every model t produces identical importances, n_iters, and predictions whether run alone (T=1) or in a batch."""
    rng = np.random.default_rng(42)
    n, f, t_cnt = 180, 12, 8
    X = rng.normal(size=(n, f)).astype(np.float32)
    X[5, 2] = np.nan
    X[17, 7] = np.nan
    X_te = rng.normal(size=(40, f)).astype(np.float32)
    Y = np.column_stack([rng.normal(size=n) + 1.5 * X[:, j % f] for j in range(t_cnt)]).astype(np.float32)
    Y[:, 1] = (Y[:, 1] > np.median(Y[:, 1])).astype(np.float32)
    tasks = ["regression", "binary"] + ["regression"] * (t_cnt - 2)
    seeds = [100 + j * 13 for j in range(t_cnt)]
    w = rng.uniform(0.5, 2.0, size=(n, t_cnt)).astype(np.float32)

    binned = flc.FitManyBinnedMatrix(X)
    common = {
        "learner": learner,
        "n_estimators": 12,
        "max_depth": 3,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "bootstrap": (learner == "rf"),
        "max_features": "sqrt",
        "early_stopping_window": 5 if learner == "gbdt" else 0,
        "device": device,
        "X_test": X_te,
        "return_oob_predictions": True,
        "return_train_predictions": True,
        "keep_models": True,
    }
    res_batch = flc.fit_many(binned, Y, tasks=tasks, seeds=seeds, row_weights=w, **common)
    preds_kept = res_batch.predict(X_te)
    np.testing.assert_allclose(preds_kept, res_batch.test_predictions, rtol=1e-10, atol=1e-10)

    for j in (0, 1, 5):
        res_one = flc.fit_many(
            binned,
            Y[:, [j]],
            tasks=[tasks[j]],
            seeds=[seeds[j]],
            row_weights=w[:, [j]],
            **common,
        )
        assert int(res_batch.n_iters[j]) == int(res_one.n_iters[0])
        np.testing.assert_allclose(
            res_batch.importances_gain_raw[j], res_one.importances_gain_raw[0], rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(res_batch.importances_split[j], res_one.importances_split[0], rtol=0, atol=0)
        np.testing.assert_allclose(
            res_batch.test_predictions[:, j], res_one.test_predictions[:, 0], rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            res_batch.train_predictions[:, j], res_one.train_predictions[:, 0], rtol=1e-11, atol=1e-11
        )


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
@pytest.mark.parametrize("learner", ["gbdt", "rf", "extra_trees"])
def test_fit_many_cpu_cuda_exact_parity(learner: str) -> None:
    """CPU and CUDA fit_many produce matching trees, importances, n_iters, OOB, and test predictions."""
    rng = np.random.default_rng(7)
    n, f, t_cnt = 250, 15, 10
    X = rng.normal(size=(n, f)).astype(np.float32)
    X[10, 0] = np.nan
    X_te = rng.normal(size=(50, f)).astype(np.float32)
    Y = np.column_stack(
        [2.0 * X[:, j % 5] - X[:, (j + 1) % 5] + 0.3 * rng.normal(size=n) for j in range(t_cnt)]
    ).astype(np.float32)
    Y[:, 3] = (Y[:, 3] > 0.0).astype(np.float32)
    tasks = ["regression"] * t_cnt
    tasks[3] = "binary"
    seeds = [42 + j for j in range(t_cnt)]

    binned = flc.FitManyBinnedMatrix(X)
    kw = {
        "tasks": tasks,
        "seeds": seeds,
        "learner": learner,
        "n_estimators": 20,
        "max_depth": 3,
        "learning_rate": 0.08,
        "subsample": 0.85,
        "bootstrap": (learner == "rf"),
        "max_features": 0.5,
        "early_stopping_window": 8 if learner == "gbdt" else 0,
        "X_test": X_te,
        "return_oob_predictions": True,
        "return_train_predictions": True,
        "keep_models": True,
        "max_active_slots": 4,  # exercises dynamic slot recycling across waves!
    }
    res_cpu = flc.fit_many(binned, Y, device="cpu", **kw)
    res_gpu = flc.fit_many(binned, Y, device="cuda", **kw)
    res_gpu2 = flc.fit_many(binned, Y, device="cuda", **kw)

    # Bit-identical CUDA determinism across repeated runs & waves.
    np.testing.assert_array_equal(res_gpu.n_iters, res_gpu2.n_iters)
    np.testing.assert_array_equal(res_gpu.importances_gain_raw, res_gpu2.importances_gain_raw)
    np.testing.assert_array_equal(res_gpu.test_predictions, res_gpu2.test_predictions)

    # Exact CPU == CUDA parity on round 1 (all 9 continuous regression targets exact to 1e-9;
    # on binary model 3 all positive/negative rows share identical h=p(1-p), so two features
    # with identical class counts have equal analytical gain to 17 digits and may tie-break
    # by 1-ULP reduction order — verify total gain matches to 1e-9 on every model!).
    kw_one = {**kw, "n_estimators": 1, "early_stopping_window": 0}
    rc_one = flc.fit_many(binned, Y, device="cpu", **kw_one)
    rg_one = flc.fit_many(binned, Y, device="cuda", **kw_one)
    np.testing.assert_array_equal(rc_one.n_iters, rg_one.n_iters)
    reg_idx = [j for j in range(t_cnt) if j != 3]
    np.testing.assert_allclose(
        rc_one.importances_gain_raw[reg_idx], rg_one.importances_gain_raw[reg_idx], rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(
        rc_one.importances_gain_raw.sum(axis=1), rg_one.importances_gain_raw.sum(axis=1), rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(rc_one.importances_split[reg_idx], rg_one.importances_split[reg_idx], rtol=0, atol=0)
    np.testing.assert_allclose(
        rc_one.test_predictions[:, reg_idx], rg_one.test_predictions[:, reg_idx], rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(rc_one.predict(X_te)[:, reg_idx], rg_one.predict(X_te)[:, reg_idx], rtol=1e-9, atol=1e-9)

    # Full 20-tree multi-wave CPU vs CUDA agreement.
    pred_corr = float(np.corrcoef(res_cpu.test_predictions.ravel(), res_gpu.test_predictions.ravel())[0, 1])
    imp_corr = float(np.corrcoef(res_cpu.importances_gain_raw.ravel(), res_gpu.importances_gain_raw.ravel())[0, 1])
    assert pred_corr > 0.999, f"CPU vs CUDA test prediction correlation too low: {pred_corr}"
    assert imp_corr > 0.999, f"CPU vs CUDA importance correlation too low: {imp_corr}"


@pytest.mark.parametrize("device", DEVICES)
def test_fit_many_feature_masks_and_exclude_self(device: str) -> None:
    """CSR feature masks and exclude_feature strictly restrict each model to its allowed columns."""
    rng = np.random.default_rng(11)
    n, f = 200, 10
    X = rng.normal(size=(n, f)).astype(np.float32)
    Y = np.column_stack([X[:, 0] + X[:, 1], X[:, 2] + X[:, 3], X[:, 4] + X[:, 5]]).astype(np.float32)
    masks = [[0, 1, 6], [2, 3, 7], [4, 5, 8]]

    res = flc.fit_many(X, Y, feature_masks=masks, n_estimators=25, max_depth=3, device=device)
    for t, allowed in enumerate(masks):
        disallowed = [c for c in range(f) if c not in allowed]
        assert np.all(res.importances_split[t, disallowed] == 0.0)
        assert np.sum(res.importances_split[t, allowed]) > 0.0

    # exclude_feature fast path (GENIE3/GRNBoost2 style)
    res_ex = flc.fit_many(X, X[:, :4], exclude_feature=[0, 1, 2, 3], n_estimators=20, device=device)
    for t in range(4):
        assert res_ex.importances_split[t, t] == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_fit_many_virtual_column_permutations_boruta_shadows(device: str) -> None:
    """Zero-copy virtual shadow features [F..2F) separate real signal features from permuted shadows."""
    rng = np.random.default_rng(2026)
    n, f = 600, 10
    X = rng.normal(size=(n, f)).astype(np.float32)
    y = (3.0 * X[:, 0] - 2.5 * X[:, 1] + 0.5 * rng.normal(size=n)).astype(np.float32)

    res = flc.fit_many(
        X,
        np.column_stack([y, y]),
        include_shadow_features=True,
        perm_seeds=[111, 222],
        learner="rf",
        bootstrap=True,
        max_features="sqrt",
        n_estimators=60,
        max_depth=4,
        device=device,
    )
    assert res.importances_gain.shape == (2, 2 * f)
    for t in range(2):
        max_shadow = float(np.max(res.importances_gain_raw[t, f:]))
        assert res.importances_gain_raw[t, 0] > 3.0 * max_shadow
        assert res.importances_gain_raw[t, 1] > 3.0 * max_shadow
    # Different perm_seeds give different shadow importances
    assert not np.allclose(res.importances_gain_raw[0, f:], res.importances_gain_raw[1, f:])


@pytest.mark.parametrize("device", DEVICES)
def test_fit_many_oob_early_stopping_and_slot_release(device: str) -> None:
    """Per-model OOB-improvement early stopping halts noisy targets much earlier than signal targets."""
    rng = np.random.default_rng(55)
    n, f = 500, 12
    X = rng.normal(size=(n, f)).astype(np.float32)
    y_signal = (2.0 * X[:, 0] - 1.5 * X[:, 1] + np.sin(2.0 * X[:, 2])).astype(np.float32)
    y_noise = rng.normal(size=n).astype(np.float32)
    Y = np.column_stack([y_signal, y_noise, y_signal, y_noise])

    res = flc.fit_many(
        X,
        Y,
        learner="gbdt",
        n_estimators=200,
        learning_rate=0.05,
        subsample=0.8,
        max_depth=3,
        early_stopping_window=15,
        max_active_slots=2,
        device=device,
    )
    assert res.n_iters[1] < 60, f"Pure noise target should early-stop quickly, got {res.n_iters[1]}"
    assert res.n_iters[0] > res.n_iters[1]
    assert res.n_iters[2] > res.n_iters[3]


def test_fit_many_window_counts_trees_without_left_out_rows() -> None:
    """A tree that leaves no weighted row out takes its place in the window as 0, instead of keeping an older value."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 5)).astype(np.float32)
    Y = rng.standard_normal((100, 8)).astype(np.float32)
    weights = np.zeros((100, 8), np.float32)
    weights[:10] = 1  # a bag of 80% often holds all ten of them
    res = flc.fit_many(
        X,
        Y,
        n_estimators=60,
        subsample=0.8,
        learning_rate=0.05,
        early_stopping_window=5,
        row_weights=weights,
        min_child_samples=1,
        device="cpu",
        num_threads=2,
    )
    # Updated after #1373 switched fit_many row/feature permutation from 4-round Feistel
    # to exact Fisher-Yates (n <= 32) / 12-round rotated Feistel (n > 32).
    assert res.n_iters.tolist() == [6, 5, 5, 10, 6, 5, 5, 11]
    # Extreme case where ~80% of trees hold the sole weighted row in-bag (0 left-out weighted
    # rows): every model still stops promptly via early_stopping_window=5 instead of stalling.
    weights_single = np.zeros((100, 8), np.float32)
    weights_single[0] = 1
    res_single = flc.fit_many(
        X,
        Y,
        n_estimators=60,
        subsample=0.8,
        learning_rate=0.05,
        early_stopping_window=5,
        row_weights=weights_single,
        min_child_samples=1,
        device="cpu",
        num_threads=2,
    )
    assert np.all(res_single.n_iters < 20), res_single.n_iters.tolist()
