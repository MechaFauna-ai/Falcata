"""Comprehensive tests for Apple Silicon Metal Vector-Leaf training and prediction."""

import hashlib
from typing import Any

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _has_metal_predictor

pytestmark = pytest.mark.skipif(
    not _has_metal_predictor(),
    reason="Apple Silicon Metal backend is not available in this build/host",
)


def _md5_trees(bst: flc.Booster) -> str:
    s = bst.model_to_string()
    return hashlib.md5(s.split("\nparameters:")[0].encode()).hexdigest()


def _make_multireg(
    n: int = 2000,
    n_features: int = 16,
    n_targets: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features)).astype(np.float32)
    W = rng.normal(size=(n_features, n_targets)).astype(np.float32) * 0.6
    Y = X @ W + 0.4 * np.sin(X[:, [0]] * 1.5) * np.linspace(-1.0, 1.0, n_targets, dtype=np.float32)
    Y += rng.normal(scale=0.15, size=Y.shape).astype(np.float32)
    return X, Y.astype(np.float32)


def _make_multilabel(
    n: int = 2000,
    n_features: int = 14,
    n_targets: int = 6,
    seed: int = 101,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features)).astype(np.float32)
    W = rng.normal(size=(n_features, n_targets)).astype(np.float32) * 0.7
    logits = X @ W + np.linspace(-0.5, 0.5, n_targets, dtype=np.float32)
    probs = 1.0 / (1.0 + np.exp(-logits))
    Y = (rng.uniform(size=probs.shape) < probs).astype(np.float32)
    return X, Y


def _make_multiclass(
    n: int = 2000,
    n_features: int = 14,
    n_classes: int = 5,
    seed: int = 202,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features)).astype(np.float32)
    W = rng.normal(size=(n_features, n_classes)).astype(np.float32) * 0.8
    logits = X @ W
    y = np.argmax(logits + rng.gumbel(size=logits.shape) * 0.3, axis=1).astype(np.float32)
    return X, y


def _pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alphas: list[float]) -> float:
    losses = []
    for k, a in enumerate(alphas):
        diff = y_true - y_pred[:, k]
        losses.append(float(np.mean(np.maximum(a * diff, (a - 1.0) * diff))))
    return float(np.mean(losses))


def _train_pair(
    X: np.ndarray,
    y: np.ndarray,
    params: dict[str, Any],
    rounds: int = 15,
    categorical_feature: Any = "auto",
    weight: np.ndarray | None = None,
) -> tuple[flc.Booster, flc.Booster]:
    ds_keys = ("max_bin", "zero_as_missing", "use_missing", "verbose")
    ds_base = {k: v for k, v in params.items() if k in ds_keys}
    ds_c = flc.Dataset(
        X,
        label=y,
        weight=weight,
        categorical_feature=categorical_feature,
        params={**ds_base, "device_type": "cpu", "verbose": -1},
    )
    ds_m = flc.Dataset(
        X,
        label=y,
        weight=weight,
        categorical_feature=categorical_feature,
        params={**ds_base, "device_type": "metal", "verbose": -1},
    )
    bc = flc.train({**params, "device_type": "cpu", "verbose": -1}, ds_c, num_boost_round=rounds)
    bm = flc.train({**params, "device_type": "metal", "verbose": -1}, ds_m, num_boost_round=rounds)
    return bc, bm


@pytest.mark.parametrize("n_targets", [2, 4, 8, 16])
def test_metal_vector_leaf_multi_regression_parity_and_determinism(n_targets: int) -> None:
    X, Y = _make_multireg(n=3000, n_features=18, n_targets=n_targets, seed=10 + n_targets)
    params = {
        "objective": "multi_regression",
        "num_class": n_targets,
        "tree_mode": "vector_leaf",
        "num_leaves": 31,
        "max_depth": 6,
        "learning_rate": 0.1,
        "lambda_l2": 1.0,
        "seed": 7,
    }
    bc, bm1 = _train_pair(X, Y, params, rounds=15)
    bm2 = flc.train(
        {**params, "device_type": "metal", "verbose": -1},
        flc.Dataset(X, label=Y, params={"device_type": "metal", "verbose": -1}),
        num_boost_round=15,
    )

    assert bm1.num_trees() == 15
    assert bm1._leaf_value_dim() == n_targets
    assert _md5_trees(bm1) == _md5_trees(bm2)

    pc = bc.predict(X, device="cpu")
    pm_cpu = bm1.predict(X, device="cpu")
    pm_fast = bm1.predict(X, device="metal", deterministic=False)
    pm_det = bm1.predict(X, device="metal", deterministic=True)
    pm_det64 = bm1.predict(X.astype(np.float64), device="metal", deterministic=True)
    pm_cpu64 = bm1.predict(X.astype(np.float64), device="cpu")

    assert pm_cpu.shape == (X.shape[0], n_targets)
    rmse_c = float(np.sqrt(np.mean((pc - Y) ** 2)))
    rmse_m = float(np.sqrt(np.mean((pm_cpu - Y) ** 2)))
    assert abs(rmse_c - rmse_m) < 1e-4
    np.testing.assert_allclose(pm_fast, pm_cpu, rtol=1e-11, atol=1e-11)
    np.testing.assert_array_equal(pm_det, pm_cpu)
    np.testing.assert_array_equal(pm_det64, pm_cpu64)

    # Round-trip FALB and text
    rt_bin = flc.Booster(model_bin=bm1.model_to_binary())
    rt_txt = flc.Booster(model_str=bm1.model_to_string())
    np.testing.assert_array_equal(rt_bin.predict(X, device="metal", deterministic=True), pm_cpu)
    np.testing.assert_allclose(rt_txt.predict(X, device="metal", deterministic=True), pm_cpu, rtol=1e-10, atol=1e-10)


def test_metal_vector_leaf_multi_label_and_sigmoid_prediction() -> None:
    X, Y = _make_multilabel(n=2500, n_features=14, n_targets=6, seed=31)
    params = {
        "objective": "multi_label",
        "num_class": 6,
        "sigmoid": 1.3,
        "tree_mode": "vector_leaf",
        "num_leaves": 31,
        "max_depth": 5,
        "learning_rate": 0.1,
        "seed": 11,
    }
    bc, bm = _train_pair(X, Y, params, rounds=15)
    assert bm.num_trees() == 15
    assert bm._leaf_value_dim() == 6

    pc = bc.predict(X, device="cpu")
    pm_cpu = bm.predict(X, device="cpu")
    pm_fast = bm.predict(X, device="metal", deterministic=False)
    pm_det = bm.predict(X, device="metal", deterministic=True)
    pm_raw_cpu = bm.predict(X, raw_score=True, device="cpu")
    pm_raw_det = bm.predict(X, raw_score=True, device="metal", deterministic=True)
    pm_leaf_cpu = bm.predict(X, pred_leaf=True, device="cpu")
    pm_leaf_metal = bm.predict(X, pred_leaf=True, device="metal")

    assert np.all((pm_cpu > 0.0) & (pm_cpu < 1.0))
    np.testing.assert_allclose(pm_cpu, pc, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(pm_fast, pm_cpu, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(pm_det, pm_cpu)
    np.testing.assert_array_equal(pm_raw_det, pm_raw_cpu)
    np.testing.assert_array_equal(pm_leaf_metal, pm_leaf_cpu)


def test_metal_vector_leaf_multi_quantile_renew_tree_output() -> None:
    rng = np.random.default_rng(77)
    X = rng.normal(size=(3000, 12)).astype(np.float32)
    y = (1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2] ** 2 + rng.normal(scale=0.5, size=3000)).astype(np.float32)
    alphas = [0.1, 0.35, 0.65, 0.9]
    params = {
        "objective": "multi_quantile",
        "num_class": 4,
        "quantile_alpha": alphas,
        "tree_mode": "vector_leaf",
        "num_leaves": 31,
        "max_depth": 5,
        "learning_rate": 0.1,
        "seed": 19,
    }
    bc, bm = _train_pair(X, y, params, rounds=20)
    pc = bc.predict(X, device="cpu")
    pm_cpu = bm.predict(X, device="cpu")
    pm_det = bm.predict(X, device="metal", deterministic=True)

    loss_c = _pinball_loss(y, pc, alphas)
    loss_m = _pinball_loss(y, pm_cpu, alphas)
    assert abs(loss_c - loss_m) < 0.02
    assert loss_m < _pinball_loss(y, np.zeros_like(pm_cpu), alphas) * 0.6
    # Quantile outputs should be predominantly ordered across alpha levels
    assert np.mean(pm_cpu[:, 0] <= pm_cpu[:, 3]) > 0.95
    np.testing.assert_array_equal(pm_det, pm_cpu)


@pytest.mark.parametrize("objective", ["multiclass", "multiclassova"])
def test_metal_vector_leaf_multiclass_objectives(objective: str) -> None:
    X, y = _make_multiclass(n=2000, n_features=12, n_classes=5, seed=88)
    params = {
        "objective": objective,
        "num_class": 5,
        "tree_mode": "vector_leaf",
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "seed": 5,
    }
    bc, bm = _train_pair(X, y, params, rounds=15)
    assert bm.num_trees() == 15
    pc = bc.predict(X, device="cpu")
    pm_cpu = bm.predict(X, device="cpu")
    pm_det = bm.predict(X, device="metal", deterministic=True)
    pm_fast = bm.predict(X, device="metal", deterministic=False)

    if objective == "multiclass":
        np.testing.assert_allclose(pm_cpu.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(pm_cpu, pc, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(pm_fast, pm_cpu, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(pm_det, pm_cpu)


@pytest.mark.parametrize("sketch_method", ["auto", "random_proj", "top_k", "random_sample"])
def test_metal_vector_leaf_sketchboost_high_target_count(sketch_method: str) -> None:
    X, Y = _make_multireg(n=2000, n_features=14, n_targets=24, seed=55)
    params = {
        "objective": "multi_regression",
        "num_class": 24,
        "tree_mode": "vector_leaf",
        "sketch_method": sketch_method,
        "sketch_outputs": 0 if sketch_method == "auto" else 6,
        "num_leaves": 31,
        "max_depth": 5,
        "learning_rate": 0.1,
        "seed": 23,
    }
    bc, bm = _train_pair(X, Y, params, rounds=12)
    assert bm.num_trees() == 12
    assert bm._leaf_value_dim() == 24

    pc = bc.predict(X, device="cpu")
    pm_cpu = bm.predict(X, device="cpu")
    pm_fast = bm.predict(X, device="metal", deterministic=False)
    pm_det = bm.predict(X, device="metal", deterministic=True)

    assert pm_cpu.shape == (X.shape[0], 24)
    rmse_c = float(np.sqrt(np.mean((pc - Y) ** 2)))
    rmse_m = float(np.sqrt(np.mean((pm_cpu - Y) ** 2)))
    assert abs(rmse_c - rmse_m) < 1e-3
    np.testing.assert_allclose(pm_fast, pm_cpu, rtol=1e-11, atol=1e-11)
    np.testing.assert_array_equal(pm_det, pm_cpu)


def test_metal_vector_leaf_categorical_onehot_and_many_vs_many() -> None:
    rng = np.random.default_rng(123)
    n = 4000
    c_oh = rng.integers(0, 4, size=n).astype(np.float32)  # one-hot (<= max_cat_to_onehot)
    c_mvm = rng.integers(0, 18, size=n).astype(np.float32)  # many-vs-many
    num = rng.normal(size=(n, 6)).astype(np.float32)
    X = np.column_stack([c_oh, c_mvm, num]).astype(np.float32)
    lut_mvm = np.sin(np.arange(18, dtype=np.float32) * 0.7)
    Y = np.column_stack(
        [
            (c_oh == 2).astype(np.float32) * 2.0 + lut_mvm[c_mvm.astype(int)] + 0.5 * num[:, 0],
            (c_oh == 1).astype(np.float32) * -1.5 + 0.8 * lut_mvm[c_mvm.astype(int)] - 0.3 * num[:, 1],
            0.5 * num[:, 2] + 0.4 * (c_oh == 3).astype(np.float32),
            -0.7 * lut_mvm[c_mvm.astype(int)] + 0.3 * num[:, 3],
        ]
    ).astype(np.float32)

    params = {
        "objective": "multi_regression",
        "num_class": 4,
        "tree_mode": "vector_leaf",
        "num_leaves": 31,
        "max_depth": 5,
        "max_cat_to_onehot": 4,
        "cat_l2": 5.0,
        "cat_smooth": 10.0,
        "learning_rate": 0.1,
        "seed": 9,
    }
    bc, bm = _train_pair(X, Y, params, rounds=15, categorical_feature=[0, 1])
    pc = bc.predict(X, device="cpu")
    pm_cpu = bm.predict(X, device="cpu")
    pm_fast = bm.predict(X, device="metal", deterministic=False)
    pm_det = bm.predict(X, device="metal", deterministic=True)
    pm_det64 = bm.predict(X.astype(np.float64), device="metal", deterministic=True)
    pm_cpu64 = bm.predict(X.astype(np.float64), device="cpu")

    rmse_c = float(np.sqrt(np.mean((pc - Y) ** 2)))
    rmse_m = float(np.sqrt(np.mean((pm_cpu - Y) ** 2)))
    assert abs(rmse_c - rmse_m) < 1e-3
    np.testing.assert_allclose(pm_fast, pm_cpu, rtol=1e-11, atol=1e-11)
    np.testing.assert_array_equal(pm_det, pm_cpu)
    np.testing.assert_array_equal(pm_det64, pm_cpu64)


@pytest.mark.parametrize("zero_as_missing", [False, True])
def test_metal_vector_leaf_missing_values_nan_and_zero(zero_as_missing: bool) -> None:
    rng = np.random.default_rng(321 + int(zero_as_missing))
    n = 3500
    X = rng.normal(size=(n, 10)).astype(np.float32)
    mask_nan = rng.random(size=X.shape) < 0.2
    mask_zero = rng.random(size=X.shape) < 0.2
    X[mask_zero] = 0.0
    X[mask_nan] = np.nan

    sig0 = np.where(np.isnan(X[:, 0]), 2.5, X[:, 0])
    sig1 = np.where(np.isnan(X[:, 1]) | (X[:, 1] == 0.0), -2.0, X[:, 1])
    Y = np.column_stack([sig0 + 0.5 * sig1, -0.8 * sig0 + sig1, 0.3 * sig0 * sig1]).astype(np.float32)

    params = {
        "objective": "multi_regression",
        "num_class": 3,
        "tree_mode": "vector_leaf",
        "zero_as_missing": zero_as_missing,
        "num_leaves": 31,
        "max_depth": 5,
        "learning_rate": 0.1,
        "seed": 13,
    }
    bc, bm = _train_pair(X, Y, params, rounds=15)
    pc = bc.predict(X, device="cpu")
    pm_cpu = bm.predict(X, device="cpu")
    pm_det = bm.predict(X, device="metal", deterministic=True)
    pm_det64 = bm.predict(X.astype(np.float64), device="metal", deterministic=True)
    pm_cpu64 = bm.predict(X.astype(np.float64), device="cpu")

    rmse_c = float(np.sqrt(np.mean((pc - Y) ** 2)))
    rmse_m = float(np.sqrt(np.mean((pm_cpu - Y) ** 2)))
    assert abs(rmse_c - rmse_m) < 1e-3
    np.testing.assert_array_equal(pm_det, pm_cpu)
    np.testing.assert_array_equal(pm_det64, pm_cpu64)


def test_metal_vector_leaf_bagging_feature_fraction_weights_and_partial_predict() -> None:
    X, Y = _make_multireg(n=3000, n_features=16, n_targets=4, seed=404)
    rng = np.random.default_rng(405)
    weights = rng.uniform(0.5, 2.0, size=X.shape[0]).astype(np.float32)

    params = {
        "objective": "multi_regression",
        "num_class": 4,
        "tree_mode": "vector_leaf",
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "feature_fraction": 0.6,
        "lambda_l2": 2.5,
        "min_data_in_leaf": 15,
        "num_leaves": 31,
        "max_depth": 5,
        "learning_rate": 0.1,
        "seed": 29,
    }
    bc, bm = _train_pair(X, Y, params, rounds=16, weight=weights)
    pc = bc.predict(X, device="cpu")
    pm_cpu = bm.predict(X, device="cpu")
    rmse_c = float(np.sqrt(np.mean((pc - Y) ** 2)))
    rmse_m = float(np.sqrt(np.mean((pm_cpu - Y) ** 2)))
    assert abs(rmse_c - rmse_m) < 0.02

    # Partial range prediction (start_iteration + num_iteration)
    p_slice_cpu = bm.predict(X, start_iteration=3, num_iteration=7, device="cpu")
    p_slice_det = bm.predict(X, start_iteration=3, num_iteration=7, device="metal", deterministic=True)
    p_slice_fast = bm.predict(X, start_iteration=3, num_iteration=7, device="metal", deterministic=False)
    np.testing.assert_array_equal(p_slice_det, p_slice_cpu)
    np.testing.assert_allclose(p_slice_fast, p_slice_cpu, rtol=1e-11, atol=1e-11)

    p_leaf_slice_cpu = bm.predict(X, start_iteration=3, num_iteration=7, pred_leaf=True, device="cpu")
    p_leaf_slice_metal = bm.predict(X, start_iteration=3, num_iteration=7, pred_leaf=True, device="metal")
    np.testing.assert_array_equal(p_leaf_slice_metal, p_leaf_slice_cpu)


def test_metal_vector_leaf_edge_cases_quantized_wide_bins_and_t1() -> None:
    X, Y = _make_multireg(n=1500, n_features=10, n_targets=4, seed=505)

    # 1. Wide bins (max_bin=511) cleanly fall back without crashing
    params_wide = {
        "objective": "multi_regression",
        "num_class": 4,
        "tree_mode": "vector_leaf",
        "max_bin": 511,
        "num_leaves": 15,
        "seed": 3,
    }
    bc_w, bm_w = _train_pair(X, Y, params_wide, rounds=5)
    np.testing.assert_allclose(
        bm_w.predict(X, device="metal", deterministic=True), bc_w.predict(X), rtol=1e-6, atol=1e-6
    )

    # 2. Quantized fixedpoint mode works cleanly
    params_q = {
        "objective": "multi_regression",
        "num_class": 4,
        "tree_mode": "vector_leaf",
        "quant_mode": "fixedpoint",
        "num_leaves": 15,
        "seed": 4,
    }
    bc_q, bm_q = _train_pair(X, Y, params_q, rounds=8)
    np.testing.assert_allclose(bm_q.predict(X, device="cpu"), bc_q.predict(X, device="cpu"), rtol=1e-3, atol=1e-3)

    # 3. Single-target vector_leaf T=1 plumbing milestone on Metal
    bst_t1 = flc.train(
        {
            "objective": "regression",
            "tree_mode": "vector_leaf",
            "device_type": "metal",
            "num_leaves": 15,
            "seed": 7,
            "verbose": -1,
        },
        flc.Dataset(X, label=Y[:, 0], params={"device_type": "metal", "verbose": -1}),
        num_boost_round=5,
    )
    assert bst_t1._leaf_value_dim() == 1
    assert np.all(np.isfinite(bst_t1.predict(X, device="metal")))

    # 4. Stump / no-split tree handled cleanly (min_data_in_leaf > n/2)
    bst_stump = flc.train(
        {
            "objective": "multi_regression",
            "num_class": 4,
            "tree_mode": "vector_leaf",
            "device_type": "metal",
            "min_data_in_leaf": 1000,
            "seed": 7,
            "verbose": -1,
        },
        flc.Dataset(X, label=Y, params={"device_type": "metal", "verbose": -1}),
        num_boost_round=3,
    )
    np.testing.assert_array_equal(
        bst_stump.predict(X, device="metal", deterministic=True),
        bst_stump.predict(X, device="cpu"),
    )


@pytest.mark.parametrize("n_rows", [8192, 8193, 16384])
def test_metal_vector_leaf_large_partition_and_multiblock_hist(n_rows: int) -> None:
    """Exercise small/large partition boundary (8192 vs 8193) and multi-block partial reduction (B > 1)."""
    rng = np.random.default_rng(600 + n_rows)
    c_oh = rng.integers(0, 4, size=n_rows).astype(np.float32)
    c_mvm = rng.integers(0, 14, size=n_rows).astype(np.float32)
    X_num = rng.normal(size=(n_rows, 10)).astype(np.float32)
    X = np.column_stack([c_oh, c_mvm, X_num]).astype(np.float32)
    lut = np.cos(np.arange(14, dtype=np.float32) * 0.6)
    Y = np.column_stack(
        [
            X_num[:, 0] + 0.6 * lut[c_mvm.astype(int)] + (c_oh == 1).astype(np.float32),
            -0.7 * X_num[:, 1] + 0.5 * X_num[:, 2] - (c_oh == 3).astype(np.float32),
            0.4 * X_num[:, 3] * X_num[:, 4] + 0.3 * lut[c_mvm.astype(int)],
            0.8 * X_num[:, 5] - 0.5 * X_num[:, 6],
        ]
    ).astype(np.float32)

    params = {
        "objective": "multi_regression",
        "num_class": 4,
        "tree_mode": "vector_leaf",
        "num_leaves": 31,
        "max_depth": 6,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "learning_rate": 0.1,
        "seed": 31,
    }
    bc, bm = _train_pair(X, Y, params, rounds=8, categorical_feature=[0, 1])
    pc = bc.predict(X, device="cpu")
    pm_cpu = bm.predict(X, device="cpu")
    pm_det = bm.predict(X, device="metal", deterministic=True)
    rmse_c = float(np.sqrt(np.mean((pc - Y) ** 2)))
    rmse_m = float(np.sqrt(np.mean((pm_cpu - Y) ** 2)))
    assert abs(rmse_c - rmse_m) < 0.01
    np.testing.assert_array_equal(pm_det, pm_cpu)


def test_metal_vector_leaf_multi_quantile_weighted_bagged_large() -> None:
    """Exercise multi_quantile RenewTreeOutputVector with weights, bagging, and multi-TG partitioning (>8192 rows)."""
    rng = np.random.default_rng(707)
    n = 12000
    X = rng.normal(size=(n, 10)).astype(np.float32)
    y = (1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.4 * X[:, 2] ** 2 + rng.normal(scale=0.5, size=n)).astype(np.float32)
    w = rng.uniform(0.5, 2.0, size=n).astype(np.float32)
    alphas = [0.1, 0.35, 0.65, 0.9]
    params = {
        "objective": "multi_quantile",
        "num_class": 4,
        "quantile_alpha": alphas,
        "tree_mode": "vector_leaf",
        "num_leaves": 31,
        "max_depth": 5,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "learning_rate": 0.1,
        "seed": 41,
    }
    bc, bm = _train_pair(X, y, params, rounds=10, weight=w)
    pc = bc.predict(X, device="cpu")
    pm_cpu = bm.predict(X, device="cpu")
    pm_det = bm.predict(X, device="metal", deterministic=True)
    assert abs(_pinball_loss(y, pc, alphas) - _pinball_loss(y, pm_cpu, alphas)) < 0.015
    np.testing.assert_array_equal(pm_det, pm_cpu)


def test_metal_vector_leaf_multiclass_categorical_and_feature_contri_reset() -> None:
    """Test multiclass with categoricals and resetting feature_contri back to uniform 1.0."""
    rng = np.random.default_rng(808)
    n = 2400
    cat = rng.integers(0, 12, size=n).astype(np.float32)
    X_num = rng.normal(size=(n, 6)).astype(np.float32)
    X = np.column_stack([cat, X_num]).astype(np.float32)
    logits = np.column_stack(
        [
            X_num[:, 0] + (cat % 4 == 0).astype(np.float32) * 1.5,
            X_num[:, 1] + (cat % 4 == 1).astype(np.float32) * 1.5,
            X_num[:, 2] + (cat % 4 == 2).astype(np.float32) * 1.5,
            X_num[:, 3] + (cat % 4 == 3).astype(np.float32) * 1.5,
        ]
    )
    y = np.argmax(logits + rng.gumbel(size=logits.shape) * 0.25, axis=1).astype(np.float32)

    params = {
        "objective": "multiclass",
        "num_class": 4,
        "tree_mode": "vector_leaf",
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "seed": 51,
    }
    bc, bm = _train_pair(X, y, params, rounds=10, categorical_feature=[0])
    pc = bc.predict(X, device="cpu")
    pm_cpu = bm.predict(X, device="cpu")
    pm_det = bm.predict(X, device="metal", deterministic=True)
    acc_c = float(np.mean(np.argmax(pc, axis=1) == y.astype(int)))
    acc_m = float(np.mean(np.argmax(pm_cpu, axis=1) == y.astype(int)))
    assert abs(acc_c - acc_m) < 0.03
    np.testing.assert_array_equal(pm_det, pm_cpu)

    # Verify feature_contri reset clears GPU penalties back to 1.0
    X_r, Y_r = _make_multireg(n=1000, n_features=6, n_targets=3, seed=809)
    ds_m = flc.Dataset(X_r, label=Y_r, params={"device_type": "metal", "verbose": -1})
    bst = flc.Booster(
        params={
            "objective": "multi_regression",
            "num_class": 3,
            "tree_mode": "vector_leaf",
            "device_type": "metal",
            "feature_contri": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "num_leaves": 7,
            "seed": 7,
            "verbose": -1,
        },
        train_set=ds_m,
    )
    bst.update()
    bst.reset_parameter({"feature_contri": [1.0] * 6})
    bst.update()
    assert np.all(np.isfinite(bst.predict(X_r, device="metal", deterministic=True)))


def test_metal_vector_leaf_large_scale_targets_no_gain_overflow() -> None:
    """Regression test: +/-1e17 targets must not overflow float32 dd_sqr() in split gain."""
    rng = np.random.default_rng(909)
    n = 1000
    X = rng.normal(size=(n, 6)).astype(np.float32)
    cat = (X[:, 0] > 0.0).astype(np.float32)
    X = np.column_stack([X, cat]).astype(np.float32)
    sign = np.where(X[:, 0] > 0.0, 1.0, -1.0)
    Y = np.column_stack(
        [
            sign * 1e17,
            -sign * 1e17,
            np.where(X[:, 1] > 0.0, 1e17, -1e17),
            (0.5 * sign + 0.5 * np.where(X[:, 1] > 0.0, 1.0, -1.0)) * 1e17,
        ]
    ).astype(np.float32)

    # 1. Pure numerical + categorical with +/-1e17 targets: Metal must fit cleanly (not stop at constant)
    params = {
        "objective": "multi_regression",
        "num_class": 4,
        "tree_mode": "vector_leaf",
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.2,
        "seed": 7,
    }
    bc, bm = _train_pair(X, Y, params, rounds=10, categorical_feature=[6])
    pc = bc.predict(X, device="cpu")
    pm_cpu = bm.predict(X, device="cpu")
    pm_det = bm.predict(X, device="metal", deterministic=True)

    # Verify Metal actually split and reduced error dramatically (not stuck at constant ~0)
    rmse_const = float(np.sqrt(np.mean(Y.astype(np.float64) ** 2)))
    rmse_c = float(np.sqrt(np.mean((pc - Y.astype(np.float64)) ** 2)))
    rmse_m = float(np.sqrt(np.mean((pm_cpu - Y.astype(np.float64)) ** 2)))
    assert rmse_m < rmse_const * 0.25
    assert abs(rmse_m - rmse_c) / rmse_const < 1e-3
    np.testing.assert_array_equal(pm_det, pm_cpu)

    # 2. Extreme cross-target dynamic range (1e17 vs 1e-17) falls back cleanly to CPU fp64
    Y_mix = np.column_stack([sign * 1e17, sign * 1e-17]).astype(np.float32)
    params_mix = {**params, "num_class": 2, "min_gain_to_split": 1.0}
    bc_mix, bm_mix = _train_pair(X[:, :6], Y_mix, params_mix, rounds=5)
    np.testing.assert_allclose(
        bm_mix.predict(X[:, :6], device="cpu"),
        bc_mix.predict(X[:, :6], device="cpu"),
        rtol=1e-6,
        atol=1e-6,
    )
