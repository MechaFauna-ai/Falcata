# coding: utf-8
"""CPU vs CUDA feature parity tests for Issue #1033.

Covers:
1. CPU Ensemble parity: shared_feature_sampling=True, member_train_starts/ends
   (TimeSeriesSplit), and multiclass batched CV (multi_logloss & multi_error).
2. CPU multi-target tree_mode=vector_leaf across all 6 objectives, all 4
   SketchBoost modes, categoricals, missing values, bagging, and serialization.
3. CPU quantized gradient training (quant_mode=stochastic & quant_mode=fixedpoint)
   across regression, binary, imbalanced binary (outlier-robust scale), multiclass,
   oblivious trees, bagging (in-bag error feedback), vector_leaf, and negative-hessian
   rejection for custom objectives.
"""

from typing import Any, Dict

import numpy as np
import pytest

import falcata as flc
from falcata.ensemble import _POLICY_FOLD_MASK, _run_ensemble_train_cuda


def _cuda_available() -> bool:
    try:
        X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
        y = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
        params = {"device_type": "cuda", "objective": "regression", "min_data_in_leaf": 1, "verbose": -1}
        ds = flc.Dataset(X, label=y, params=params).construct()
        flc.train(params, ds, num_boost_round=1)
        return True
    except Exception:
        return False


_HAS_CUDA = _cuda_available()
_REQUIRES_CUDA = pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU not available")


# ---------------------------------------------------------------------------
# 1. CPU Ensemble parity (FLC_EnsembleTrainCPUEx3)
# ---------------------------------------------------------------------------


@_REQUIRES_CUDA
def test_ensemble_cpu_shared_feature_sampling_parity():
    rng = np.random.default_rng(101)
    X = rng.normal(size=(300, 12)).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + X[:, 2] + rng.normal(0, 0.2, size=300)).astype(np.float32)
    base = {
        "objective": "regression",
        "num_leaves": 7,
        "learning_rate": 0.1,
        "feature_fraction": 0.5,
        "feature_fraction_seed": 17,
        "min_data_in_leaf": 5,
        "verbose": -1,
    }
    e_cpu = flc.Ensemble(params={**base, "device_type": "cpu"}, members=4, feature_sampling="shared_per_iter").fit(
        X, y, num_boost_round=12
    )
    e_gpu = flc.Ensemble(params={**base, "device_type": "cuda"}, members=4, feature_sampling="shared_per_iter").fit(
        X, y, num_boost_round=12
    )
    assert e_cpu.cost_report()["shared_feature_sampling"] is True
    assert e_gpu.cost_report()["shared_feature_sampling"] is True
    np.testing.assert_allclose(e_cpu.predict(X, device="cpu"), e_gpu.predict(X, device="cpu"), atol=1e-10, rtol=1e-10)


def test_ensemble_cpu_shared_feature_sampling_heterogeneous_mask_fallback():
    rng = np.random.default_rng(102)
    X = rng.normal(size=(160, 8)).astype(np.float32)
    y = (X[:, 0] - X[:, 1] > 0.0).astype(np.float32)
    masks = np.ones((2, 8), dtype=np.uint8)
    masks[1, 0] = 0
    ens = flc.Ensemble(
        params={"objective": "binary", "device_type": "cpu", "feature_fraction": 0.75, "num_leaves": 7, "verbose": -1},
        members=2,
        feature_sampling="shared_per_iter",
    ).fit(X, y, num_boost_round=5, member_feature_masks=masks)
    assert ens.cost_report()["shared_feature_sampling"] is False
    assert np.all(np.isfinite(ens.predict(X, device="cpu")))


@_REQUIRES_CUDA
def test_ensemble_cpu_member_train_starts_ends_parity():
    rng = np.random.default_rng(103)
    N = 300
    X = rng.normal(size=(N, 10)).astype(np.float32)
    y = (1.5 * X[:, 0] - X[:, 1] + rng.normal(0, 0.25, size=N)).astype(np.float32)
    base = {
        "objective": "regression",
        "num_leaves": 7,
        "learning_rate": 0.1,
        "min_data_in_leaf": 5,
        "verbose": -1,
    }
    folds = np.full(N, 255, dtype=np.uint8)
    folds[100:150] = 0
    folds[150:200] = 1
    folds[200:250] = 2
    folds[250:300] = 3
    ds_cpu = flc.Dataset(X, label=y, params={**base, "device_type": "cpu"}).construct()
    ds_gpu = flc.Dataset(X, label=y, params={**base, "device_type": "cuda"}).construct()

    common: Dict[str, Any] = {
        "member_overrides": [{}] * 4,
        "member_row_policies": [_POLICY_FOLD_MASK] * 4,
        "member_fold_ids": [0, 1, 2, 3],
        "member_row_params": [1.0] * 4,
        "member_row_stochastic": [1] * 4,
        "member_seeds": [1, 2, 3, 4],
        "member_max_iterations": [-1] * 4,
        "member_feature_masks": None,
        "member_oof_groups": None,
        "num_oof_groups": 1,
        "member_apply_base_row_mult": None,
        "member_early_stopping_rounds": None,
        "member_valid_metric_kinds": None,
        "fold_ids": folds,
        "base_row_mult": None,
        "base_row_mult_exempt_fold": None,
        "shared_feature_sampling": False,
        "num_boost_round": 15,
        "early_stopping_rounds": 0,
        "early_stopping_mode": 0,
        "return_oof": True,
        "oof_raw_score": False,
        "valid_metric_kind": 1,
        "member_train_starts": [0, 20, 40, 60],
        "member_train_ends": [100, 150, 200, 250],
    }
    r_cpu = _run_ensemble_train_cuda(
        train_set=ds_cpu, base_params={**base, "device_type": "cpu"}, use_cpu=True, **common
    )
    r_gpu = _run_ensemble_train_cuda(
        train_set=ds_gpu, base_params={**base, "device_type": "cuda"}, use_cpu=False, **common
    )

    assert np.all(np.isnan(r_cpu["oof_predictions"][:100]))
    assert np.all(np.isnan(r_gpu["oof_predictions"][:100]))
    np.testing.assert_allclose(r_cpu["oof_predictions"][100:], r_gpu["oof_predictions"][100:], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(r_cpu["valid_metrics"], r_gpu["valid_metrics"], atol=1e-10, rtol=1e-10)


@_REQUIRES_CUDA
@pytest.mark.parametrize("vmk", [6, 7], ids=["multi_logloss", "multi_error"])
@pytest.mark.parametrize("oof_raw_score", [False, True], ids=["prob", "raw"])
def test_ensemble_cpu_multiclass_parity(vmk: int, oof_raw_score: bool):
    rng = np.random.default_rng(104)
    N = 300
    X = rng.normal(size=(N, 10)).astype(np.float32)
    y = np.argmax(np.column_stack([X[:, 0], X[:, 1], -X[:, 0] - X[:, 1]]), axis=1).astype(np.float32)
    folds = (np.arange(N) % 3).astype(np.uint8)
    base = {
        "objective": "multiclass",
        "num_class": 3,
        "num_leaves": 7,
        "learning_rate": 0.1,
        "feature_fraction": 0.7,
        "feature_fraction_seed": 23,
        "min_data_in_leaf": 5,
        "verbose": -1,
    }
    ds_cpu = flc.Dataset(X, label=y, params={**base, "device_type": "cpu"}).construct()
    ds_gpu = flc.Dataset(X, label=y, params={**base, "device_type": "cuda"}).construct()
    common: Dict[str, Any] = {
        "member_overrides": [{}] * 3,
        "member_row_policies": [_POLICY_FOLD_MASK] * 3,
        "member_fold_ids": [0, 1, 2],
        "member_row_params": [1.0] * 3,
        "member_row_stochastic": [1] * 3,
        "member_seeds": [1, 2, 3],
        "member_max_iterations": [-1] * 3,
        "member_feature_masks": None,
        "member_oof_groups": None,
        "num_oof_groups": 1,
        "member_apply_base_row_mult": None,
        "member_early_stopping_rounds": None,
        "member_valid_metric_kinds": None,
        "fold_ids": folds,
        "base_row_mult": None,
        "base_row_mult_exempt_fold": None,
        "shared_feature_sampling": True,
        "num_boost_round": 12,
        "early_stopping_rounds": 4,
        "early_stopping_mode": 2,
        "return_oof": True,
        "oof_raw_score": oof_raw_score,
        "valid_metric_kind": vmk,
        "num_class": 3,
    }
    r_cpu = _run_ensemble_train_cuda(
        train_set=ds_cpu, base_params={**base, "device_type": "cpu"}, use_cpu=True, **common
    )
    r_gpu = _run_ensemble_train_cuda(
        train_set=ds_gpu, base_params={**base, "device_type": "cuda"}, use_cpu=False, **common
    )

    assert r_cpu["oof_predictions"].shape == (N, 3)
    assert r_cpu["stats"]["shared_feature_sampling"] is True
    assert r_cpu["best_iterations"] == r_gpu["best_iterations"]
    np.testing.assert_allclose(r_cpu["oof_predictions"], r_gpu["oof_predictions"], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(r_cpu["valid_metrics"], r_gpu["valid_metrics"], atol=1e-10, rtol=1e-10)


# ---------------------------------------------------------------------------
# 2. CPU multi-target tree_mode=vector_leaf
# ---------------------------------------------------------------------------


def _make_vector_leaf_dataset(seed: int = 201):
    rng = np.random.default_rng(seed)
    N, P = 360, 12
    X = rng.normal(size=(N, P)).astype(np.float32)
    X[rng.random(N) < 0.08, 0] = np.nan
    X[:, 11] = rng.integers(0, 6, size=N).astype(np.float32)
    return X, rng


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    ("case_name", "extra_params"),
    [
        ("multi_regression", {"objective": "multi_regression", "num_class": 4}),
        ("multi_quantile", {"objective": "multi_quantile", "num_class": 3, "quantile_alphas": [0.1, 0.5, 0.9]}),
        ("multiclass", {"objective": "multiclass", "num_class": 4}),
        ("multiclassova", {"objective": "multiclassova", "num_class": 4}),
        ("multi_label", {"objective": "multi_label", "num_class": 5}),
        ("distributional", {"objective": "distributional", "dist_family": "normal", "num_class": 2}),
    ],
)
def test_vector_leaf_cpu_all_six_objectives_parity(case_name: str, extra_params: Dict[str, Any]):
    X, rng = _make_vector_leaf_dataset(201)
    N = X.shape[0]
    if case_name == "multi_regression":
        y = np.column_stack(
            [X[:, 1] * 2.0 - X[:, 2], np.sin(X[:, 2]) + X[:, 3], X[:, 4] ** 2, X[:, 5] + (X[:, 11] == 2)]
        ).astype(np.float32)
    elif case_name in ("multi_quantile", "distributional"):
        y = (X[:, 1] * 1.5 - X[:, 2] + rng.normal(0, 0.4, size=N)).astype(np.float32)
    elif case_name in ("multiclass", "multiclassova"):
        y = np.argmax(np.column_stack([X[:, 1], X[:, 2], -X[:, 1], X[:, 3] - X[:, 2]]), axis=1).astype(np.float32)
    else:
        y = np.column_stack([X[:, 1] > 0, X[:, 2] > 0.3, X[:, 3] < -0.2, X[:, 4] + X[:, 5] > 0, X[:, 11] > 2]).astype(
            np.float32
        )

    base = {
        "tree_mode": "vector_leaf",
        "quant_mode": "none",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "lambda_l2": 1.0,
        "seed": 123,
        "verbose": -1,
        **extra_params,
    }
    ds_cpu = flc.Dataset(X, label=y, categorical_feature=[11], params={**base, "device_type": "cpu"}).construct()
    ds_gpu = flc.Dataset(X, label=y, categorical_feature=[11], params={**base, "device_type": "cuda"}).construct()
    m_cpu = flc.train({**base, "device_type": "cpu"}, ds_cpu, num_boost_round=10)
    m_gpu = flc.train({**base, "device_type": "cuda"}, ds_gpu, num_boost_round=10)

    p_cpu = m_cpu.predict(X)
    p_gpu = m_gpu.predict(X)
    assert p_cpu.shape == p_gpu.shape
    assert np.all(np.isfinite(p_cpu))

    # Reload roundtrip must be exact.
    m_reload = flc.Booster(model_str=m_cpu.model_to_string())
    np.testing.assert_allclose(p_cpu, m_reload.predict(X), atol=1e-12, rtol=1e-12)

    if case_name == "multiclassova":
        # Exact tie-breaks on pure leaves can occasionally differ by 1 leaf split; verify tight mean parity.
        assert float(np.mean(np.abs(p_cpu - p_gpu))) < 1e-2
    elif case_name == "multi_quantile":
        # Discrete piecewise-constant pinball gradients can produce exact gain ties on later rounds;
        # verify exact round-1 RenewTreeOutputVector parity and tight 10-round pinball loss parity.
        m_cpu1 = flc.train({**base, "device_type": "cpu"}, ds_cpu, num_boost_round=1)
        m_gpu1 = flc.train({**base, "device_type": "cuda"}, ds_gpu, num_boost_round=1)
        np.testing.assert_allclose(m_cpu1.predict(X), m_gpu1.predict(X), atol=1e-10, rtol=1e-10)
        alphas = extra_params["quantile_alphas"]
        pinball_cpu = float(
            np.mean(
                [np.mean(np.maximum(a * (y - p_cpu[:, k]), (a - 1) * (y - p_cpu[:, k]))) for k, a in enumerate(alphas)]
            )
        )
        pinball_gpu = float(
            np.mean(
                [np.mean(np.maximum(a * (y - p_gpu[:, k]), (a - 1) * (y - p_gpu[:, k]))) for k, a in enumerate(alphas)]
            )
        )
        assert abs(pinball_cpu - pinball_gpu) < 2e-3
    else:
        np.testing.assert_allclose(p_cpu, p_gpu, atol=1e-10, rtol=1e-10)


@_REQUIRES_CUDA
@pytest.mark.parametrize("sketch_method", ["auto", "top_k", "random_sample", "random_proj"])
def test_vector_leaf_cpu_sketchboost_modes_parity(sketch_method: str):
    X, rng = _make_vector_leaf_dataset(202)
    y = (X[:, 1:7] @ rng.normal(size=(6, 20))).astype(np.float32)
    base = {
        "tree_mode": "vector_leaf",
        "quant_mode": "none",
        "objective": "multi_regression",
        "num_class": 20,
        "sketch_method": sketch_method,
        "sketch_outputs": 6,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "lambda_l2": 1.0,
        "seed": 77,
        "verbose": -1,
    }
    ds_cpu = flc.Dataset(X, label=y, categorical_feature=[11], params={**base, "device_type": "cpu"}).construct()
    ds_gpu = flc.Dataset(X, label=y, categorical_feature=[11], params={**base, "device_type": "cuda"}).construct()
    m_cpu = flc.train({**base, "device_type": "cpu"}, ds_cpu, num_boost_round=10)
    m_gpu = flc.train({**base, "device_type": "cuda"}, ds_gpu, num_boost_round=10)
    np.testing.assert_allclose(m_cpu.predict(X), m_gpu.predict(X), atol=1e-10, rtol=1e-10)


@_REQUIRES_CUDA
def test_vector_leaf_cpu_many_vs_many_categorical_parity():
    X, rng = _make_vector_leaf_dataset(203)
    X[:, 11] = rng.integers(0, 12, size=X.shape[0]).astype(np.float32)
    y = np.column_stack([X[:, 1] + (X[:, 11] % 3), X[:, 2] - (X[:, 11] > 5), X[:, 3]]).astype(np.float32)
    base = {
        "tree_mode": "vector_leaf",
        "quant_mode": "none",
        "objective": "multi_regression",
        "num_class": 3,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "max_cat_to_onehot": 4,
        "lambda_l2": 1.0,
        "seed": 5,
        "verbose": -1,
    }
    ds_cpu = flc.Dataset(X, label=y, categorical_feature=[11], params={**base, "device_type": "cpu"}).construct()
    ds_gpu = flc.Dataset(X, label=y, categorical_feature=[11], params={**base, "device_type": "cuda"}).construct()
    m_cpu = flc.train({**base, "device_type": "cpu"}, ds_cpu, num_boost_round=10)
    m_gpu = flc.train({**base, "device_type": "cuda"}, ds_gpu, num_boost_round=10)
    np.testing.assert_allclose(m_cpu.predict(X), m_gpu.predict(X), atol=1e-10, rtol=1e-10)


def test_vector_leaf_cpu_bagging_converges():
    X, rng = _make_vector_leaf_dataset(204)
    y = np.column_stack([2.0 * X[:, 1] - X[:, 2], X[:, 3] ** 2 - X[:, 4]]).astype(np.float32)
    base = {
        "tree_mode": "vector_leaf",
        "objective": "multi_regression",
        "num_class": 2,
        "device_type": "cpu",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "bagging_seed": 9,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, params=base).construct()
    bst = flc.train(base, ds, num_boost_round=25)
    preds = bst.predict(X)
    rmse = float(np.sqrt(np.mean((preds - y) ** 2)))
    null_rmse = float(np.sqrt(np.mean((y - y.mean(axis=0)) ** 2)))
    assert rmse < 0.5 * null_rmse


# ---------------------------------------------------------------------------
# 3. CPU quantized gradient training (stochastic & fixedpoint)
# ---------------------------------------------------------------------------


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    ("extra_params", "atol"),
    [
        ({"quant_mode": "stochastic", "quant_train_renew_leaf": False}, 1e-10),
        ({"quant_mode": "stochastic", "quant_bins": 16, "quant_train_renew_leaf": True}, 1e-10),
        ({"quant_mode": "fixedpoint", "quant_train_renew_leaf": True}, 1e-10),
        ({"quant_mode": "fixedpoint", "tree_growth": "oblivious", "max_depth": 4}, 1e-6),
    ],
    ids=["stochastic-auto-norenew", "stochastic-16-renew", "fixedpoint-64-renew", "fixedpoint-oblivious"],
)
def test_quantized_cpu_regression_parity_and_determinism(extra_params: Dict[str, Any], atol: float):
    rng = np.random.default_rng(77)
    N, P = 600, 10
    X = rng.normal(size=(N, P)).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + X[:, 2] * X[:, 3] + rng.normal(0, 0.3, size=N)).astype(np.float32)
    base = {
        "objective": "regression",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "lambda_l2": 1.0,
        "seed": 42,
        "verbose": -1,
        **extra_params,
    }
    ds_cpu1 = flc.Dataset(X, label=y, params={**base, "device_type": "cpu"}).construct()
    ds_cpu2 = flc.Dataset(X, label=y, params={**base, "device_type": "cpu"}).construct()
    ds_gpu = flc.Dataset(X, label=y, params={**base, "device_type": "cuda"}).construct()

    m_cpu1 = flc.train({**base, "device_type": "cpu"}, ds_cpu1, num_boost_round=15)
    m_cpu2 = flc.train({**base, "device_type": "cpu"}, ds_cpu2, num_boost_round=15)
    m_gpu = flc.train({**base, "device_type": "cuda"}, ds_gpu, num_boost_round=15)

    p_cpu1 = m_cpu1.predict(X)
    p_cpu2 = m_cpu2.predict(X)
    p_gpu = m_gpu.predict(X)
    np.testing.assert_array_equal(p_cpu1, p_cpu2)
    np.testing.assert_allclose(p_cpu1, p_gpu, atol=atol, rtol=1e-6)


@_REQUIRES_CUDA
def test_quantized_cpu_imbalanced_binary_robust_scale_parity():
    rng = np.random.default_rng(301)
    N, P = 1000, 10
    X = rng.normal(size=(N, P)).astype(np.float32)
    score = 2.0 * X[:, 0] + X[:, 1] - 0.5 * X[:, 2]
    y = (score > np.quantile(score, 0.985)).astype(np.float32)
    base = {
        "objective": "binary",
        "quant_mode": "fixedpoint",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "lambda_l2": 1.0,
        "seed": 42,
        "verbose": -1,
    }
    ds_cpu = flc.Dataset(X, label=y, params={**base, "device_type": "cpu"}).construct()
    ds_gpu = flc.Dataset(X, label=y, params={**base, "device_type": "cuda"}).construct()
    m_cpu = flc.train({**base, "device_type": "cpu"}, ds_cpu, num_boost_round=20)
    m_gpu = flc.train({**base, "device_type": "cuda"}, ds_gpu, num_boost_round=20)
    p_cpu = m_cpu.predict(X)
    p_gpu = m_gpu.predict(X)
    assert np.all(np.isfinite(p_cpu))
    # Verify strong ranking signal on the rare positive class and tight parity with CUDA.
    assert float(p_cpu[y == 1].mean()) > float(p_cpu[y == 0].mean()) * 3.0
    assert float(np.mean(np.abs(p_cpu - p_gpu))) < 5e-3


def test_quantized_cpu_bagging_error_feedback_and_multiclass():
    rng = np.random.default_rng(302)
    N, P = 450, 8
    X = rng.normal(size=(N, P)).astype(np.float32)
    y_mc = np.argmax(np.column_stack([X[:, 0], X[:, 1], -X[:, 0] - X[:, 1]]), axis=1).astype(np.float32)
    for qm in ("stochastic", "fixedpoint"):
        params = {
            "device_type": "cpu",
            "objective": "multiclass",
            "num_class": 3,
            "quant_mode": qm,
            "bagging_fraction": 0.75,
            "bagging_freq": 1,
            "bagging_seed": 11,
            "num_leaves": 15,
            "learning_rate": 0.1,
            "seed": 7,
            "verbose": -1,
        }
        ds1 = flc.Dataset(X, label=y_mc, params=params).construct()
        ds2 = flc.Dataset(X, label=y_mc, params=params).construct()
        m1 = flc.train(params, ds1, num_boost_round=20)
        m2 = flc.train(params, ds2, num_boost_round=20)
        p1, p2 = m1.predict(X), m2.predict(X)
        np.testing.assert_array_equal(p1, p2)
        acc = float(np.mean(np.argmax(p1, axis=1) == y_mc.astype(int)))
        assert acc > 0.85


@_REQUIRES_CUDA
@pytest.mark.parametrize("quant_mode", ["stochastic", "fixedpoint"])
def test_quantized_cpu_vector_leaf_parity(quant_mode: str):
    rng = np.random.default_rng(303)
    N, P = 400, 10
    X = rng.normal(size=(N, P)).astype(np.float32)
    y = np.column_stack([2.0 * X[:, 0], -1.5 * X[:, 1], X[:, 2] + X[:, 3]]).astype(np.float32)
    base = {
        "tree_mode": "vector_leaf",
        "objective": "multi_regression",
        "num_class": 3,
        "quant_mode": quant_mode,
        "quant_train_renew_leaf": False,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "lambda_l2": 1.0,
        "seed": 42,
        "verbose": -1,
    }
    ds_cpu = flc.Dataset(X, label=y, params={**base, "device_type": "cpu"}).construct()
    ds_gpu = flc.Dataset(X, label=y, params={**base, "device_type": "cuda"}).construct()
    m_cpu = flc.train({**base, "device_type": "cpu"}, ds_cpu, num_boost_round=12)
    m_gpu = flc.train({**base, "device_type": "cuda"}, ds_gpu, num_boost_round=12)
    np.testing.assert_allclose(m_cpu.predict(X), m_gpu.predict(X), atol=1e-6, rtol=1e-6)


def test_quantized_cpu_rejects_negative_hessian_custom_objective():
    rng = np.random.default_rng(304)
    X = rng.normal(size=(100, 4)).astype(np.float32)
    y = rng.normal(size=100).astype(np.float32)

    def bad_obj(preds, train_data):
        grad = preds - train_data.get_label()
        hess = np.ones_like(grad)
        hess[0] = -1.0
        return grad, hess

    params = {"device_type": "cpu", "quant_mode": "fixedpoint", "objective": bad_obj, "verbose": -1}
    ds = flc.Dataset(X, label=y, params={"device_type": "cpu", "verbose": -1}).construct()
    with pytest.raises(flc.basic.FalcataError, match="negative hessians"):
        flc.train(params, ds, num_boost_round=1)


# =============================================================================
# 4. CPU-Only Regression Tests from Codex / Claude Review & Fuzzing (#1035)
# =============================================================================


@pytest.mark.parametrize("quant_mode", ["stochastic", "fixedpoint"])
def test_quantized_cpu_renew_preserves_monotonicity(quant_mode: str):
    """Quantized leaf renewal must preserve monotone constraints on CPU."""
    rng = np.random.default_rng(1)
    X = np.arange(100, dtype=np.float32).reshape(-1, 1)
    y = rng.normal(size=100).astype(np.float32)
    params = {
        "device_type": "cpu",
        "objective": "regression",
        "quant_mode": quant_mode,
        "quant_train_renew_leaf": True,
        "monotone_constraints": [1],
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.1,
        "seed": 42,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, params={"min_data_in_leaf": 5, "device_type": "cpu", "verbose": -1}).construct()
    bst = flc.train(params, ds, num_boost_round=5)
    preds = bst.predict(X)
    assert np.all(np.diff(preds) >= -1e-12), (
        f"Monotonicity violated under {quant_mode}: min diff={np.min(np.diff(preds))}"
    )


@pytest.mark.parametrize("quant_mode", ["stochastic", "fixedpoint"])
def test_quantized_cpu_reset_parameter_preserves_quantizer_state(quant_mode: str):
    """ResetConfig with unchanged/unrelated params must preserve Philox iter counter and EF residuals."""
    rng = np.random.default_rng(401)
    X = rng.normal(size=(200, 6)).astype(np.float32)
    y = (2.0 * X[:, 0] - X[:, 1] + rng.normal(0, 0.2, size=200)).astype(np.float32)
    base = {
        "device_type": "cpu",
        "objective": "regression",
        "quant_mode": quant_mode,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 42,
        "verbose": -1,
    }
    ds1 = flc.Dataset(X, label=y, params={"min_data_in_leaf": 10, "device_type": "cpu", "verbose": -1}).construct()
    ds2 = flc.Dataset(X, label=y, params={"min_data_in_leaf": 10, "device_type": "cpu", "verbose": -1}).construct()
    m_plain = flc.train(base, ds1, num_boost_round=6)
    m_reset = flc.train(
        base,
        ds2,
        num_boost_round=6,
        callbacks=[flc.reset_parameter(learning_rate=[0.1] * 6)],
    )
    np.testing.assert_array_equal(m_plain.predict(X), m_reset.predict(X))


@pytest.mark.parametrize("quant_mode", ["stochastic", "fixedpoint"])
def test_quantized_cpu_rejects_nan_gradients_from_custom_objective(quant_mode: str):
    """Custom objectives returning NaN gradients must fail cleanly rather than corrupting quantized output."""
    rng = np.random.default_rng(402)
    X = rng.normal(size=(100, 4)).astype(np.float32)
    y = rng.normal(size=100).astype(np.float32)

    def nan_obj(preds, train_data):
        grad = preds - train_data.get_label()
        hess = np.ones_like(grad)
        grad[0] = np.nan
        return grad, hess

    params = {"device_type": "cpu", "quant_mode": quant_mode, "objective": nan_obj, "verbose": -1}
    ds = flc.Dataset(X, label=y, params={"device_type": "cpu", "verbose": -1}).construct()
    with pytest.raises(flc.basic.FalcataError, match="non-finite"):
        flc.train(params, ds, num_boost_round=1)


def test_quantized_cpu_deterministic_thread_invariance():
    """deterministic=True with fixedpoint + renewal must be bit-identical across thread counts."""
    rng = np.random.default_rng(403)
    N = 8192
    X = rng.normal(size=(N, 4)).astype(np.float32)
    y = (X[:, 0] - 0.5 * X[:, 1] + rng.normal(0, 0.3, size=N)).astype(np.float32)
    base = {
        "device_type": "cpu",
        "objective": "regression",
        "quant_mode": "fixedpoint",
        "quant_train_renew_leaf": True,
        "deterministic": True,
        "force_col_wise": True,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "seed": 7,
        "verbose": -1,
    }
    ds1 = flc.Dataset(X, label=y, params={**base, "num_threads": 1}).construct()
    ds4 = flc.Dataset(X, label=y, params={**base, "num_threads": 4}).construct()
    m1 = flc.train({**base, "num_threads": 1}, ds1, num_boost_round=5)
    m4 = flc.train({**base, "num_threads": 4}, ds4, num_boost_round=5)
    np.testing.assert_array_equal(m1.predict(X), m4.predict(X))


def test_quantized_cpu_missing_multiclass_class_slots():
    """Fixedpoint multiclass with an absent class must train cleanly and deterministically."""
    rng = np.random.default_rng(404)
    X = rng.normal(size=(240, 6)).astype(np.float32)
    y = np.where(X[:, 0] > 0.0, 2.0, 0.0).astype(np.float32)  # class 1 absent
    params = {
        "device_type": "cpu",
        "objective": "multiclass",
        "num_class": 3,
        "quant_mode": "fixedpoint",
        "num_leaves": 7,
        "learning_rate": 0.1,
        "seed": 9,
        "verbose": -1,
    }
    ds1 = flc.Dataset(X, label=y, params=params).construct()
    ds2 = flc.Dataset(X, label=y, params=params).construct()
    m1 = flc.train(params, ds1, num_boost_round=10)
    m2 = flc.train(params, ds2, num_boost_round=10)
    p1, p2 = m1.predict(X), m2.predict(X)
    np.testing.assert_array_equal(p1, p2)
    assert np.all(np.isfinite(p1))
    assert float(p1[:, 1].max()) < 0.05


def test_vector_leaf_cpu_many_vs_many_cat_l2_and_cat_smooth_zero():
    """Many-vs-many categorical vector_leaf must apply lambda_l2 + cat_l2 to leaf outputs and handle cat_smooth=0."""
    n_per_cat = 100
    n_cats = 8
    N = n_per_cat * n_cats
    cat = np.repeat(np.arange(n_cats, dtype=np.float32), n_per_cat)
    X = np.column_stack([cat, np.zeros(N, dtype=np.float32)])
    # Categories 0..3 -> [-1, -2]; categories 4..7 -> [+1, +2].
    sign = np.where(cat < 4, -1.0, 1.0).astype(np.float32)
    y = np.column_stack([sign * 1.0, sign * 2.0]).astype(np.float32)
    params = {
        "device_type": "cpu",
        "objective": "multi_regression",
        "num_class": 2,
        "tree_mode": "vector_leaf",
        "num_leaves": 2,
        "learning_rate": 1.0,
        "lambda_l2": 0.0,
        "cat_l2": 100.0,
        "max_cat_to_onehot": 4,
        "min_data_in_leaf": 10,
        "min_data_per_group": 10,
        "boost_from_average": False,
        "verbose": -1,
    }
    ds = flc.Dataset(
        X, label=y, categorical_feature=[0], params={"min_data_in_leaf": 10, "device_type": "cpu", "verbose": -1}
    ).construct()
    bst = flc.train(params, ds, num_boost_round=1)
    preds = bst.predict(X)
    # 400 rows per child, sum_h = 400, cat_l2 = 100 => 400 / (400 + 100) = 0.8 -> (+/-0.8, +/-1.6).
    np.testing.assert_allclose(np.abs(preds[:, 0]), 0.8, atol=1e-6)
    np.testing.assert_allclose(np.abs(preds[:, 1]), 1.6, atol=1e-6)

    # Also verify cat_smooth=0.0 with deeper splits (unoccupied categories in descendant leaves) has no NaN/UB.
    rng = np.random.default_rng(405)
    X2 = np.column_stack([cat, rng.normal(size=N).astype(np.float32)])
    ds2 = flc.Dataset(
        X2, label=y, categorical_feature=[0], params={"min_data_in_leaf": 5, "device_type": "cpu", "verbose": -1}
    ).construct()
    bst2 = flc.train({**params, "num_leaves": 8, "cat_smooth": 0.0, "min_data_in_leaf": 5}, ds2, num_boost_round=3)
    assert np.all(np.isfinite(bst2.predict(X2)))


def test_vector_leaf_cpu_recomputes_internal_values_after_full_refit():
    """After full-target vector refit (e.g. random_proj), internal_value must be in target-0 space, not sketch space."""
    rng = np.random.default_rng(406)
    N, P, T = 200, 6, 4
    X = rng.normal(size=(N, P)).astype(np.float32)
    y = rng.normal(size=(N, T)).astype(np.float32)
    y[:, 0] += 200.0
    params = {
        "device_type": "cpu",
        "objective": "multi_regression",
        "num_class": T,
        "tree_mode": "vector_leaf",
        "sketch_method": "random_proj",
        "sketch_outputs": 2,
        "num_leaves": 7,
        "learning_rate": 1.0,
        "boost_from_average": False,
        "min_data_in_leaf": 10,
        "seed": 42,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, params={"min_data_in_leaf": 10, "device_type": "cpu", "verbose": -1}).construct()
    bst = flc.train(params, ds, num_boost_round=1)
    root = bst.dump_model()["tree_info"][0]["tree_structure"]
    assert abs(float(root["internal_value"]) - 200.0) < 10.0


def test_ensemble_cpu_explicit_train_range_no_future_label_leakage():
    """Explicit train ranges must compute calibrated validation prior strictly over [train_start, train_end)."""
    rng = np.random.default_rng(407)
    N, P = 200, 6
    X = rng.normal(size=(N, P)).astype(np.float32)
    y_base = (X[:, 0] > 0.0).astype(np.float32)
    y_future0 = y_base.copy()
    y_future0[150:] = 0.0
    y_future1 = y_base.copy()
    y_future1[150:] = 1.0
    fold_ids = np.full(N, 255, dtype=np.uint8)
    fold_ids[100:150] = 0

    def run(y_arr):
        ds = flc.Dataset(
            X, label=y_arr, params={"min_data_in_leaf": 5, "device_type": "cpu", "verbose": -1}
        ).construct()
        return _run_ensemble_train_cuda(
            train_set=ds,
            base_params={
                "objective": "binary",
                "num_leaves": 7,
                "learning_rate": 0.1,
                "min_data_in_leaf": 5,
                "verbose": -1,
            },
            member_overrides=[{}],
            member_row_policies=[_POLICY_FOLD_MASK],
            member_fold_ids=[0],
            member_row_params=[1.0],
            member_row_stochastic=[0],
            member_seeds=[42],
            member_max_iterations=[0],
            fold_ids=fold_ids,
            base_row_mult=None,
            shared_feature_sampling=False,
            num_boost_round=5,
            early_stopping_rounds=0,
            early_stopping_mode=0,
            return_oof=True,
            oof_raw_score=False,
            valid_metric_kind=4,  # calibrated binary logloss
            use_cpu=True,
            member_train_starts=[0],
            member_train_ends=[100],
        )

    r0, r1 = run(y_future0), run(y_future1)
    np.testing.assert_allclose(r0["valid_metrics"], r1["valid_metrics"], atol=0.0, rtol=0.0)


def test_ensemble_cpu_missing_fold_returns_nan_and_validates_multiclass_labels():
    """Absent validation fold must return NaN OOF/metrics (no uninitialized memory), and bad val labels must fail."""
    rng = np.random.default_rng(408)
    N, P, C = 90, 5, 3
    X = rng.normal(size=(N, P)).astype(np.float32)
    y = (np.arange(N) % C).astype(np.float32)
    fold_ids = np.zeros(N, dtype=np.uint8)  # fold 1 is absent

    ds = flc.Dataset(X, label=y, params={"min_data_in_leaf": 3, "device_type": "cpu", "verbose": -1}).construct()
    res = _run_ensemble_train_cuda(
        train_set=ds,
        base_params={"objective": "multiclass", "num_class": C, "num_leaves": 7, "min_data_in_leaf": 3, "verbose": -1},
        member_overrides=[{}],
        member_row_policies=[_POLICY_FOLD_MASK],
        member_fold_ids=[1],
        member_row_params=[1.0],
        member_row_stochastic=[0],
        member_seeds=[7],
        member_max_iterations=[0],
        fold_ids=fold_ids,
        base_row_mult=None,
        shared_feature_sampling=False,
        num_boost_round=3,
        early_stopping_rounds=0,
        early_stopping_mode=0,
        return_oof=True,
        oof_raw_score=False,
        valid_metric_kind=6,
        use_cpu=True,
        num_class=C,
    )
    assert res["oof_predictions"] is not None
    assert np.all(np.isnan(res["oof_predictions"]))
    assert np.all(np.isnan(res["valid_metrics"]))

    # Validation-only out-of-range multiclass label must be rejected up front.
    y_bad = y.copy()
    fold_ids_val = np.zeros(N, dtype=np.uint8)
    fold_ids_val[-1] = 1
    y_bad[-1] = 99.0
    ds_bad = flc.Dataset(
        X, label=y_bad, params={"min_data_in_leaf": 3, "device_type": "cpu", "verbose": -1}
    ).construct()
    with pytest.raises(flc.basic.FalcataError, match="multiclass label"):
        _run_ensemble_train_cuda(
            train_set=ds_bad,
            base_params={
                "objective": "multiclass",
                "num_class": C,
                "num_leaves": 7,
                "min_data_in_leaf": 3,
                "verbose": -1,
            },
            member_overrides=[{}],
            member_row_policies=[_POLICY_FOLD_MASK],
            member_fold_ids=[1],
            member_row_params=[1.0],
            member_row_stochastic=[0],
            member_seeds=[7],
            member_max_iterations=[0],
            fold_ids=fold_ids_val,
            base_row_mult=None,
            shared_feature_sampling=False,
            num_boost_round=2,
            early_stopping_rounds=0,
            early_stopping_mode=0,
            return_oof=False,
            oof_raw_score=False,
            valid_metric_kind=6,
            use_cpu=True,
            num_class=C,
        )


def test_ensemble_cpu_rf_shared_feature_sampling_and_public_multiclass_api():
    """RF honors shared_feature_sampling on CPU, and public Ensemble supports multiclass on CPU."""
    rng = np.random.default_rng(409)
    N, P = 240, 12
    X = rng.normal(size=(N, P)).astype(np.float32)
    y_reg = (X @ rng.normal(size=P)).astype(np.float32)

    ens_rf = flc.Ensemble(
        params={
            "device_type": "cpu",
            "boosting": "rf",
            "objective": "regression",
            "feature_fraction": 0.4,
            "feature_fraction_seed": 19,
            "bagging_fraction": 1.0,
            "bagging_freq": 0,
            "num_leaves": 7,
            "min_data_in_leaf": 5,
            "verbose": -1,
        },
        members=2,
        feature_sampling="shared_per_iter",
        num_boost_round=5,
    ).fit(X, y_reg)
    roots0 = [t["tree_structure"]["split_feature"] for t in ens_rf.boosters_[0].dump_model()["tree_info"]]
    roots1 = [t["tree_structure"]["split_feature"] for t in ens_rf.boosters_[1].dump_model()["tree_info"]]
    assert roots0 == roots1, f"RF shared_feature_sampling mismatch: {roots0} vs {roots1}"

    # Public Ensemble multiclass fit & predict on CPU (non-CV + CV with OOF).
    y_mc = np.argmax(np.column_stack([X[:, 0], X[:, 1], -X[:, 0] - X[:, 1]]), axis=1).astype(np.float32)
    ens_mc = flc.Ensemble(
        params={
            "device_type": "cpu",
            "objective": "multiclass",
            "num_class": 3,
            "num_leaves": 7,
            "learning_rate": 0.1,
            "min_data_in_leaf": 5,
            "verbose": -1,
        },
        members=flc.Bags(k=2, rows=flc.Subsample(0.8)),
        num_boost_round=6,
    ).fit(X, y_mc)
    probs = ens_mc.predict(X)
    assert probs.shape == (N, 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert float(np.mean(np.argmax(probs, axis=1) == y_mc.astype(int))) > 0.75
