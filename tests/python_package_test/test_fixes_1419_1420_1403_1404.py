# coding: utf-8
"""Regression tests for #1419, #1420, #1403, and #1404 (RF refit, Breiman refit, CPU oblivious counts, CUDA PGBM det)."""

import os

import numpy as np
import pytest

import falcata as flc

_CUDA_AVAILABLE = os.environ.get("TASK", "") == "cuda"
_skip_if_no_cuda = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA-only test")
_DEVICES = ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
def test_rf_refit_averages_training_score_and_continues_updating(device, objective):
    """Issue #1419: RF refit must average training scores over trees and keep averaging on update()."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 6))
    extra = {}
    if objective == "regression":
        y = X[:, 0] + X[:, 1] * X[:, 2] + 10.0
        metric = "l2"
    elif objective == "binary":
        y = (X[:, 0] + X[:, 1] * X[:, 2] > 0.3).astype(np.float64)
        metric = "binary_logloss"
    else:
        logits = np.column_stack([X[:, 0], X[:, 1], -X[:, 0] - X[:, 1]])
        y = np.argmax(logits, axis=1).astype(np.float64)
        metric = "multi_logloss"
        extra["num_class"] = 3

    params = {
        "boosting": "rf",
        "feature_fraction": 0.6,
        "objective": objective,
        "metric": metric,
        "device_type": device,
        "verbosity": -1,
        "seed": 1,
        **extra,
    }
    forest = flc.train(params, flc.Dataset(X, y), 6)
    refitted = forest.refit(X, y, decay_rate=0.0)

    def _expected(booster):
        pred = booster.predict(X)
        if objective == "regression":
            return float(np.mean((pred - y) ** 2))
        p = np.clip(pred, 1e-15, 1.0 - 1e-15)
        if objective == "binary":
            return float(-np.mean(np.where(y > 0, np.log(p), np.log(1.0 - p))))
        return float(-np.mean(np.log(p[np.arange(len(y)), y.astype(np.int64)])))

    assert refitted.eval_train()[0][2] == pytest.approx(_expected(refitted), rel=1e-6)
    for _ in range(2):
        refitted.update()
        assert refitted.eval_train()[0][2] == pytest.approx(_expected(refitted), rel=1e-6)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("boost_from_average", [False, True])
def test_rf_breiman_leaves_refit_and_refit_many(device, boost_from_average):
    """Issue #1420: refit and refit_many preserve Breiman binary RF leaves and honor decay_rate."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 6))
    y = (X[:, 0] + X[:, 1] * X[:, 2] > 0.8).astype(float)
    y2 = (X[:, 0] - 0.5 * X[:, 2] > 0.0).astype(float)

    params = {
        "boosting": "rf",
        "feature_fraction": 0.6,
        "objective": "binary",
        "metric": "binary_logloss",
        "rf_breiman_leaves": True,
        "rf_leaf_smoothing": 1.0,
        "boost_from_average": boost_from_average,
        "device_type": device,
        "deterministic": True,
        "verbosity": -1,
        "seed": 1,
    }
    forest = flc.train(params, flc.Dataset(X, y), 12)
    orig_raw = forest.predict(X, raw_score=True)

    # decay_rate=0 on training data reproduces the exact trained Breiman leaves
    ref0 = forest.refit(X, y, decay_rate=0.0)
    np.testing.assert_allclose(ref0.predict(X, raw_score=True), orig_raw, rtol=1e-11, atol=1e-11)
    p0 = np.clip(ref0.predict(X), 1e-15, 1.0 - 1e-15)
    expected_ll = float(-np.mean(np.where(y > 0, np.log(p0), np.log(1.0 - p0))))
    assert ref0.eval_train()[0][2] == pytest.approx(expected_ll, rel=1e-6)

    # decay_rate=1 on a different target keeps original leaves unchanged
    ref1 = forest.refit(X, y2, decay_rate=1.0)
    np.testing.assert_array_equal(ref1.predict(X, raw_score=True), orig_raw)

    # decay_rate=0.35 blends old and new Breiman leaves linearly, matching refit_many
    ref_new0 = forest.refit(X, y2, decay_rate=0.0)
    ref_blend = forest.refit(X, y2, decay_rate=0.35)
    expected_blend = 0.35 * orig_raw + 0.65 * ref_new0.predict(X, raw_score=True)
    np.testing.assert_allclose(ref_blend.predict(X, raw_score=True), expected_blend, rtol=1e-11, atol=1e-11)

    many = forest.refit_many(X, np.column_stack([y, y2]), decay_rate=0.35)
    np.testing.assert_allclose(many[0].predict(X, raw_score=True), orig_raw, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(many[1].predict(X, raw_score=True), expected_blend, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("const_label", [0.0, 1.0])
def test_rf_breiman_leaves_refit_constant_class(device, const_label):
    """Constant-class binary RF must keep BoostFromScore outputs on zero-decay refit."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(400, 4))
    y = np.full(400, const_label, dtype=np.float64)
    params = {
        "boosting": "rf",
        "feature_fraction": 0.75,
        "objective": "binary",
        "rf_breiman_leaves": True,
        "boost_from_average": True,
        "device_type": device,
        "verbosity": -1,
        "seed": 1,
    }
    forest = flc.train(params, flc.Dataset(X, y), 4)
    ref0 = forest.refit(X, y, decay_rate=0.0)
    np.testing.assert_allclose(
        ref0.predict(X, raw_score=True), forest.predict(X, raw_score=True), rtol=1e-12, atol=1e-12
    )


def test_cpu_scalar_oblivious_sparse_weighted_exact_counts():
    """Issue #1403: sparse weighted CPU scalar oblivious trees match CUDA parity via O(nnz) exact counting."""
    import scipy.sparse as sp  # noqa: PLC0415

    rng = np.random.default_rng(7)
    X_dense = rng.normal(size=(1500, 20))
    X_dense[rng.random(X_dense.shape) < 0.95] = 0.0
    X_sp = sp.csc_matrix(X_dense)
    y = 2.0 * X_dense[:, 0] - 1.5 * X_dense[:, 1] + rng.normal(scale=0.3, size=1500)
    w = rng.uniform(0.2, 4.0, size=1500)

    params = {
        "objective": "regression",
        "tree_growth": "oblivious",
        "max_depth": 4,
        "learning_rate": 0.5,
        "min_data_in_leaf": 15,
        "quant_mode": "none",
        "device_type": "cpu",
        "num_threads": 2,
        "verbosity": -1,
    }
    b_cpu = flc.train(params, flc.Dataset(X_sp, y, weight=w), 2)
    if _CUDA_AVAILABLE:
        b_cuda = flc.train(
            {**params, "device_type": "cuda", "cuda_plan": "auto,nonquant_deterministic:on"},
            flc.Dataset(X_sp, y, weight=w),
            2,
        )
        np.testing.assert_allclose(b_cpu.predict(X_sp), b_cuda.predict(X_sp), rtol=1e-4, atol=1e-5)
    else:
        assert np.all(np.isfinite(b_cpu.predict(X_sp)))


def test_cpu_scalar_oblivious_weighted_exact_bin_counts():
    """Issue #1403: CPU scalar oblivious trees use exact bin row counts and do not lose weighted splits."""
    errors = {"weights": [], "weights, no minimums": []}
    cuda_errors = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(2000, 4))
        X[:, :2] = rng.integers(0, 25, (2000, 2))
        y = np.sin(2 * X[:, 0]) + X @ rng.normal(size=4) + 0.3 * rng.normal(size=2000)
        w = rng.uniform(0.2, 3.0, 2000)
        for name, err_list in errors.items():
            params = {
                "objective": "regression",
                "tree_growth": "oblivious",
                "max_depth": 5,
                "learning_rate": 1.0,
                "min_data_in_bin": 1,
                "quant_mode": "none",
                "device_type": "cpu",
                "num_threads": 2,
                "verbosity": -1,
            }
            if name.endswith("minimums"):
                params.update(min_data_in_leaf=0, min_sum_hessian_in_leaf=0)
            booster = flc.train(params, flc.Dataset(X, y, weight=w), 1)
            err_list.append(float(np.average((booster.predict(X) - y) ** 2, weights=w) / np.var(y)))
        if _CUDA_AVAILABLE:
            cuda_params = {
                "objective": "regression",
                "tree_growth": "oblivious",
                "max_depth": 5,
                "learning_rate": 1.0,
                "min_data_in_bin": 1,
                "quant_mode": "none",
                "device_type": "cuda",
                "cuda_plan": "auto,nonquant_deterministic:on",
                "verbosity": -1,
            }
            cb = flc.train(cuda_params, flc.Dataset(X, y, weight=w), 1)
            cuda_errors.append(float(np.average((cb.predict(X) - y) ** 2, weights=w) / np.var(y)))

    # Before the fix, CPU weighted error was ~15% worse than no-minimums (~0.1265 vs ~0.1098).
    assert np.mean(errors["weights"]) == pytest.approx(np.mean(errors["weights, no minimums"]), rel=0.01)
    if _CUDA_AVAILABLE:
        np.testing.assert_allclose(errors["weights"], cuda_errors, rtol=1e-5, atol=1e-6)


@_skip_if_no_cuda
@pytest.mark.parametrize("weighted", [False, True])
def test_cuda_oblivious_pgbm_leaf_variance_deterministic(weighted):
    """Issue #1404: CUDA scalar oblivious pgbm_leaf_variance repeats bit-identically with deterministic=True."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80_000, 6)).astype(np.float32)
    y = X @ rng.normal(size=6) + rng.normal(size=80_000)
    w = rng.uniform(0.2, 3.0, size=80_000) if weighted else None
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "tree_growth": "oblivious",
        "max_depth": 6,
        "num_leaves": 64,
        "pgbm_leaf_variance": True,
        "deterministic": True,
        "verbosity": -1,
        "seed": 1,
    }
    texts = [
        flc.train(params, flc.Dataset(X, y, weight=w), 5).model_to_string().split("parameters:")[0] for _ in range(5)
    ]
    assert "leaf_var=" in texts[0]
    assert len(set(texts)) == 1
