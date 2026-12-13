"""Tests for RidgeBlender and lightweight Ridge stacking/pruning on flc.Ensemble."""

import os

import numpy as np
import pytest

import falcata as flc

cuda_only = pytest.mark.skipif(
    os.getenv("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def test_ridge_blender_prunes_noisy_members_and_beats_equal_weights():
    rng = np.random.default_rng(42)
    n = 3000
    f1 = rng.standard_normal(n)
    f2 = rng.standard_normal(n)
    f3 = rng.standard_normal(n)
    y = 0.5 * f1 + 0.3 * f2 + 0.2 * f3 + 0.1 * rng.standard_normal(n)

    # 3 informative members + 3 pure-noise / adversarial members
    P = np.column_stack(
        [
            f1 + 0.08 * rng.standard_normal(n),
            f2 + 0.08 * rng.standard_normal(n),
            f3 + 0.08 * rng.standard_normal(n),
            rng.standard_normal(n) * 1.5,
            -0.8 * f1 + rng.standard_normal(n),
            rng.standard_normal(n) * 2.0,
        ]
    )
    P_tr, y_tr = P[:2000], y[:2000]
    P_te, y_te = P[2000:], y[2000:]

    blender = flc.RidgeBlender(non_negative=True, min_weight=0.05, fit_intercept=True).fit(P_tr, y_tr)
    assert blender.kept_indices_ is not None
    assert blender.dropped_indices_ is not None
    assert blender.weights_ is not None
    assert blender.alpha_ in blender.cv_scores_
    assert list(blender.kept_indices_) == [0, 1, 2]
    assert list(blender.dropped_indices_) == [3, 4, 5]
    assert np.all(blender.weights_[3:] == 0.0)
    assert blender.weights_[0] > blender.weights_[1] > blender.weights_[2] > 0.0

    pred_ridge = blender.predict(P_te)
    pred_eq = np.mean(P_te, axis=1)
    rmse_ridge = float(np.sqrt(np.mean((pred_ridge - y_te) ** 2)))
    rmse_eq = float(np.sqrt(np.mean((pred_eq - y_te) ** 2)))
    assert rmse_ridge < 0.3 * rmse_eq

    summary = blender.summary()
    assert summary["num_kept"] == 3
    assert summary["num_dropped"] == 3


def test_ridge_blender_collinear_unconstrained_weights_and_edge_cases():
    rng = np.random.default_rng(7)
    n = 1200
    base = rng.standard_normal(n)
    y = 2.0 * base + 1.5 + 0.2 * rng.standard_normal(n)
    # Near-collinear members plus sample weights
    P = np.column_stack(
        [
            base + 0.01 * rng.standard_normal(n),
            base + 0.02 * rng.standard_normal(n),
            base + 0.05 * rng.standard_normal(n),
        ]
    )
    sw = rng.uniform(0.5, 2.0, size=n)

    b_nn = flc.RidgeBlender(non_negative=True, normalize_weights=True, fit_intercept=True).fit(P, y, sample_weight=sw)
    assert b_nn.weights_ is not None
    np.testing.assert_allclose(np.sum(b_nn.weights_), 1.0, atol=1e-12)
    assert np.all(b_nn.weights_ >= 0.0)

    b_unc = flc.RidgeBlender(non_negative=False, min_weight=0.0, fit_intercept=True).fit(P, y)
    assert b_unc.weights_ is not None
    assert abs(b_unc.intercept_ - 1.5) < 0.1
    assert abs(float(np.sum(b_unc.weights_)) - 2.0) < 0.1

    # Constant target with intercept must preserve exact zero-weight / intercept-only solution
    P_small = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0]], dtype=np.float64)
    y_const = np.full(4, 3.0)
    b_const = flc.RidgeBlender(non_negative=True, fit_intercept=True).fit(P_small, y_const)
    assert b_const.weights_ is not None
    assert b_const.kept_indices_ is not None
    np.testing.assert_allclose(b_const.weights_, 0.0, atol=1e-12)
    assert b_const.kept_indices_.size == 0
    np.testing.assert_allclose(b_const.predict(P_small), y_const, atol=1e-12)

    # Large common offset must preserve full FP64 covariance (no false zeroing or cancellation).
    y_off = 1e7 + np.arange(8, dtype=np.float64)
    P_off = y_off[:, None]
    b_off = flc.RidgeBlender(
        alphas=0.0,
        non_negative=False,
        min_weight=0.0,
        fit_intercept=True,
        device="cpu",
    ).fit(P_off, y_off)
    assert b_off.weights_ is not None
    np.testing.assert_allclose(b_off.weights_, [1.0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(b_off.intercept_, 0.0, atol=1e-6)
    np.testing.assert_allclose(b_off.predict(P_off), y_off, rtol=1e-12, atol=1e-6)

    # Small-scale collinear Gram matrix must diagonalize cleanly via scaled Jacobi tolerances.
    x_tiny = 1e-9 * np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    P_tiny = np.column_stack([x_tiny, x_tiny])
    b_small_scale = flc.RidgeBlender(
        alphas=0.0,
        non_negative=False,
        min_weight=0.0,
        fit_intercept=False,
        device="cpu",
    ).fit(P_tiny, 2.0 * x_tiny)
    assert b_small_scale.weights_ is not None
    np.testing.assert_allclose(b_small_scale.weights_, [1.0, 1.0], rtol=1e-10, atol=1e-10)

    # K=1, n_rows < cv, and single alpha
    b_tiny = flc.RidgeBlender(alphas=1.0, cv=5, fit_intercept=True, device="cpu").fit(
        np.array([[1.0], [2.0], [3.0]]),
        np.array([2.0, 4.0, 6.0]),
    )
    assert b_tiny.weights_ is not None
    assert b_tiny.weights_.shape == (1,)
    assert b_tiny.cv_scores_ == {}

    # normalize_weights with non_negative=False must reject negative weight sum rather than flipping signs.
    with pytest.raises(flc.basic.FalcataError, match="strictly positive"):
        flc.RidgeBlender(
            alphas=0.0,
            non_negative=False,
            normalize_weights=True,
            fit_intercept=True,
            device="cpu",
        ).fit(np.array([[1.0], [2.0], [3.0], [4.0]]), np.array([-1.0, -2.0, -3.0, -4.0]))

    P_nan = P.copy()
    P_nan[0, 0] = np.nan
    with pytest.raises(flc.basic.FalcataError, match="finite"):
        flc.RidgeBlender(device="cpu").fit(P_nan, y)
    with pytest.raises(ValueError, match="min_weight"):
        flc.RidgeBlender(min_weight=1.0)
    with pytest.raises(ValueError, match="device"):
        flc.RidgeBlender(device="tpu")
    with pytest.raises(ValueError, match="fitted"):
        flc.RidgeBlender().predict(P)


@cuda_only
@pytest.mark.parametrize("non_negative", [True, False])
@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("normalize_weights", [False, True])
def test_ridge_blender_cpu_cuda_exact_parity(non_negative: bool, fit_intercept: bool, normalize_weights: bool):
    rng = np.random.default_rng(2026)
    n, k = 6000, 12
    latents = rng.standard_normal((n, 4))
    y = 0.6 * latents[:, 0] + 0.3 * latents[:, 1] - 0.25 * latents[:, 2] + 0.7 + 0.15 * rng.standard_normal(n)
    cols = [
        latents[:, 0] + 0.08 * rng.standard_normal(n),
        latents[:, 1] + 0.08 * rng.standard_normal(n),
        latents[:, 2] + 0.08 * rng.standard_normal(n),
        latents[:, 0] + 0.5 * latents[:, 1] + 0.1 * rng.standard_normal(n),
    ]
    for _ in range(k - len(cols)):
        cols.append(rng.standard_normal(n) * 1.5)
    P = np.column_stack(cols)
    sw = rng.uniform(0.2, 2.5, size=n)
    sw[::17] = 0.0  # exercise zero-weight rows on both CPU and CUDA

    b_cpu = flc.RidgeBlender(
        non_negative=non_negative,
        min_weight=0.05,
        fit_intercept=fit_intercept,
        normalize_weights=normalize_weights,
        cv=5,
        device="cpu",
    ).fit(P, y, sample_weight=sw)
    b_gpu = flc.RidgeBlender(
        non_negative=non_negative,
        min_weight=0.05,
        fit_intercept=fit_intercept,
        normalize_weights=normalize_weights,
        cv=5,
        device="cuda",
    ).fit(P, y, sample_weight=sw)

    assert b_cpu.weights_ is not None
    assert b_gpu.weights_ is not None
    assert b_cpu.kept_indices_ is not None
    assert b_gpu.kept_indices_ is not None
    assert b_cpu.alpha_ == pytest.approx(b_gpu.alpha_, rel=1e-12)
    np.testing.assert_array_equal(b_cpu.kept_indices_, b_gpu.kept_indices_)
    np.testing.assert_allclose(b_cpu.weights_, b_gpu.weights_, rtol=1e-9, atol=1e-9)
    assert b_cpu.intercept_ == pytest.approx(b_gpu.intercept_, rel=1e-9, abs=1e-9)
    assert b_cpu.elapsed_ms_ >= 0.0
    assert b_gpu.elapsed_ms_ >= 0.0

    pred_cpu = b_cpu.predict(P)
    pred_gpu = b_gpu.predict(P)
    np.testing.assert_allclose(pred_cpu, pred_gpu, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(pred_gpu, P @ b_gpu.weights_ + b_gpu.intercept_, rtol=1e-11, atol=1e-11)


@cuda_only
def test_ridge_blender_cuda_large_k_fallback_and_validation():
    rng = np.random.default_rng(314)
    # K = 60 exceeds kRidgeSmemMaxK (48), exercising the arbitrary-K two-pass CUDA path.
    n, k = 4500, 60
    z = rng.standard_normal((n, 5))
    y = 0.8 * z[:, 0] + 0.5 * z[:, 1] + 0.3 * z[:, 2] + 0.2 * rng.standard_normal(n)
    P = rng.standard_normal((n, k))
    P[:, 0] = z[:, 0] + 0.05 * rng.standard_normal(n)
    P[:, 17] = z[:, 1] + 0.05 * rng.standard_normal(n)
    P[:, 55] = z[:, 2] + 0.05 * rng.standard_normal(n)

    b_cpu = flc.RidgeBlender(non_negative=True, min_weight=0.05, fit_intercept=True, device="cpu").fit(P, y)
    b_gpu = flc.RidgeBlender(non_negative=True, min_weight=0.05, fit_intercept=True, device="cuda").fit(P, y)
    assert b_cpu.weights_ is not None
    assert b_gpu.weights_ is not None
    assert b_cpu.kept_indices_ is not None
    assert b_gpu.kept_indices_ is not None
    assert list(b_gpu.kept_indices_) == [0, 17, 55]
    np.testing.assert_array_equal(b_cpu.kept_indices_, b_gpu.kept_indices_)
    np.testing.assert_allclose(b_cpu.weights_, b_gpu.weights_, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(b_cpu.predict(P), b_gpu.predict(P), rtol=1e-9, atol=1e-9)

    # Constant target on CUDA preserves all-zero weights + exact intercept
    y_const = np.full(n, -2.5)
    b_const = flc.RidgeBlender(non_negative=True, fit_intercept=True, device="cuda").fit(P[:, :8], y_const)
    assert b_const.weights_ is not None
    assert b_const.kept_indices_ is not None
    np.testing.assert_allclose(b_const.weights_, 0.0, atol=1e-12)
    assert b_const.kept_indices_.size == 0
    np.testing.assert_allclose(b_const.predict(P[:, :8]), y_const, atol=1e-12)

    # Large common offset on CUDA preserves exact FP64 covariance (no cancellation)
    y_off = 1e7 + np.arange(8, dtype=np.float64)
    b_off_gpu = flc.RidgeBlender(
        alphas=0.0,
        non_negative=False,
        min_weight=0.0,
        fit_intercept=True,
        device="cuda",
    ).fit(y_off[:, None], y_off)
    assert b_off_gpu.weights_ is not None
    np.testing.assert_allclose(b_off_gpu.weights_, [1.0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(b_off_gpu.intercept_, 0.0, atol=1e-6)

    # CUDA fused finiteness and sample_weight checks (both smem K<=48 and fallback K>48)
    for cols in (8, 60):
        P_bad = P[:, :cols].copy()
        P_bad[123, cols - 1] = np.inf
        with pytest.raises(flc.basic.FalcataError, match="finite"):
            flc.RidgeBlender(device="cuda").fit(P_bad, y)

        y_bad = y.copy()
        y_bad[45] = np.nan
        with pytest.raises(flc.basic.FalcataError, match="finite"):
            flc.RidgeBlender(device="cuda").fit(P[:, :cols], y_bad)

        sw_bad = np.ones(n, dtype=np.float64)
        sw_bad[99] = -0.1
        with pytest.raises(flc.basic.FalcataError, match="sample_weight"):
            flc.RidgeBlender(device="cuda").fit(P[:, :cols], y, sample_weight=sw_bad)


@cuda_only
def test_ensemble_fit_weights_regression_prunes_weak_members_and_exports_pruned_booster():
    rng = np.random.default_rng(123)
    n = 3600
    X = rng.standard_normal((n, 10)).astype(np.float32)
    y = (
        2.5 * np.sin(X[:, 0] + X[:, 1]) + 1.8 * X[:, 2] * X[:, 3] - 1.2 * X[:, 4] + 0.4 * rng.standard_normal(n)
    ).astype(np.float32)
    X_tr, y_tr = X[:2000], y[:2000]
    X_va, y_va = X[2000:2800], y[2000:2800]
    X_te, y_te = X[2800:], y[2800:]

    # 4 strong diverse members + 2 severely underfit/over-regularized weak members
    ens = flc.Ensemble(
        {"device_type": "cuda", "objective": "regression", "verbosity": -1},
        members=flc.Bags(k=6, rows=flc.Subsample(0.8), seeds="per_member", base_seed=42),
        overrides={
            "num_leaves": [31, 63, 127, 63, 2, 2],
            "extra_trees": [False, True, False, True, True, True],
            "learning_rate": [0.08, 0.08, 0.05, 0.06, 0.002, 0.001],
            "lambda_l2": [1.0, 1.0, 5.0, 2.0, 500.0, 1000.0],
        },
        num_boost_round=80,
    ).fit(X_tr, y_tr)

    p_eq = ens.predict(X_te)
    rmse_eq = float(np.sqrt(np.mean((p_eq - y_te) ** 2)))

    ens.fit_weights(X_va, y_va, non_negative=True, min_weight=0.05, fit_intercept=False)
    assert ens.member_weights_ is not None
    assert ens.kept_indices_ is not None
    assert ens.dropped_indices_ is not None
    # The two severely underfit members (indices 4, 5) must be dropped!
    assert 4 in ens.dropped_indices_
    assert 5 in ens.dropped_indices_
    assert ens.member_weights_[4] == 0.0
    assert ens.member_weights_[5] == 0.0

    p_weighted = ens.predict(X_te)
    rmse_weighted = float(np.sqrt(np.mean((p_weighted - y_te) ** 2)))
    assert rmse_weighted < rmse_eq

    # Exported booster contains ONLY kept members' trees and matches predict() exactly!
    merged = ens.to_booster()
    total_trees = sum(b.num_trees() for b in ens.boosters_)
    kept_trees = sum(ens.boosters_[int(i)].num_trees() for i in ens.kept_indices_)
    assert merged.num_trees() == kept_trees
    assert merged.num_trees() < total_trees
    np.testing.assert_allclose(merged.predict(X_te), p_weighted, rtol=1e-6, atol=1e-6)

    # fit_weights_from_predictions matches fit_weights identically
    val_preds = ens.predict(X_va, members=True, raw_score=True)
    w_ref = ens.member_weights_.copy()
    ens.fit_weights_from_predictions(val_preds, y_va, non_negative=True, min_weight=0.05, fit_intercept=False)
    np.testing.assert_allclose(ens.member_weights_, w_ref, rtol=1e-12, atol=1e-12)

    # clear_weights restores uniform averaging
    ens.clear_weights()
    assert ens.member_weights_ is None
    np.testing.assert_allclose(ens.predict(X_te), p_eq, rtol=1e-6, atol=1e-6)


@cuda_only
def test_ensemble_fit_weights_binary_prob_and_intercept_guard():
    rng = np.random.default_rng(99)
    n = 3600
    X = rng.standard_normal((n, 10)).astype(np.float32)
    logits = 1.6 * X[:, 0] * X[:, 1] - 1.2 * X[:, 2] + 0.9 * np.sin(2.0 * X[:, 3])
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    X_tr, y_tr = X[:2000], y[:2000]
    X_va, y_va = X[2000:2800], y[2000:2800]
    X_te, y_te = X[2800:], y[2800:]

    ens = flc.Ensemble(
        {"device_type": "cuda", "objective": "binary", "verbosity": -1},
        members=flc.Bags(k=6, rows=flc.Subsample(0.8), seeds="per_member", base_seed=7),
        overrides={
            "num_leaves": [31, 63, 127, 63, 2, 2],
            "extra_trees": [False, True, False, True, True, True],
            "learning_rate": [0.08, 0.08, 0.05, 0.06, 0.001, 0.001],
            "lambda_l2": [1.0, 1.0, 5.0, 2.0, 500.0, 1000.0],
        },
        num_boost_round=80,
    ).fit(X_tr, y_tr)

    p_eq = ens.predict(X_te)
    brier_eq = float(np.mean((p_eq - y_te) ** 2))

    ens.fit_weights(X_va, y_va, non_negative=True, min_weight=0.05, space="prob")
    assert ens.member_weights_ is not None
    assert ens.dropped_indices_ is not None
    np.testing.assert_allclose(np.sum(ens.member_weights_), 1.0, atol=1e-12)
    assert 4 in ens.dropped_indices_
    assert 5 in ens.dropped_indices_

    p_ridge = ens.predict(X_te)
    brier_ridge = float(np.mean((p_ridge - y_te) ** 2))
    assert brier_ridge < brier_eq

    # Probability-space weights must not be silently exported as a margin-mean merged Booster
    # or applied in margin/raw_score prediction space.
    with pytest.raises(flc.basic.FalcataError, match="space='prob'"):
        ens.to_booster()
    with pytest.raises(ValueError, match="space='prob'"):
        ens.predict(X_te, raw_score=True)
    with pytest.raises(ValueError, match="space='prob'"):
        ens.predict(X_te, aggregate="margin_mean")

    # Refitting in margin space enables exact pruned Booster export and blocks prob_mean misuse
    ens.fit_weights(X_va, y_va, non_negative=True, min_weight=0.05, fit_intercept=False, space="margin")
    with pytest.raises(ValueError, match="space='margin'"):
        ens.predict(X_te, aggregate="prob_mean")
    merged = ens.to_booster()
    np.testing.assert_allclose(merged.predict(X_te), ens.predict(X_te), rtol=1e-6, atol=1e-6)

    # Unconditional nonzero intercept cannot be baked into to_booster() or corrupted onto pred_leaf/pred_contrib
    ens.fit_weights(X_va, y_va + 5.0, non_negative=True, min_weight=0.0, fit_intercept=True, space="margin")
    assert abs(ens.weight_intercept_) > 1.0
    with pytest.raises(flc.basic.FalcataError, match="weight_intercept_"):
        ens.to_booster()
    with pytest.raises(ValueError, match="weight_intercept_"):
        ens.predict(X_te, pred_leaf=True)
    with pytest.raises(ValueError, match="weight_intercept_"):
        ens.predict(X_te, pred_contrib=True)
