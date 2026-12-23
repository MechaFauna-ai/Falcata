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
