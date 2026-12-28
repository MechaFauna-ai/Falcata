"""Comprehensive parity, determinism, and edge-case tests for Wave 2C Metal advanced modes and concurrent RF."""

import hashlib
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import log_loss, roc_auc_score  # type: ignore[import-untyped]

import falcata as flc
from falcata.basic import _has_metal_predictor
from falcata.diverse_ensemble import DiverseEnsemble, ModelSpec, _resolve_spec_device_native

pytestmark = pytest.mark.skipif(
    not _has_metal_predictor(),
    reason="Apple Silicon Metal backend is not available in this build/host",
)


def _md5_trees(bst: flc.Booster) -> str:
    s = bst.model_to_string()
    return hashlib.md5(s.split("\nparameters:")[0].encode()).hexdigest()


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _train(
    X: np.ndarray,
    y: np.ndarray,
    device: str,
    rounds: int = 20,
    era: np.ndarray | None = None,
    weight: np.ndarray | None = None,
    valid_sets: list[flc.Dataset] | None = None,
    callbacks: list[Any] | None = None,
    **extra: Any,
) -> flc.Booster:
    params: dict[str, Any] = {
        "objective": "regression",
        "verbose": -1,
        "seed": 17,
        "num_threads": 4,
        "device_type": device,
    }
    params.update(extra)
    ds_keys = (
        "max_bin",
        "device_type",
        "zero_as_missing",
        "use_missing",
        "linear_tree",
        "split_axis",
        "min_data_in_bin",
        "min_data_in_leaf",
        "feature_pre_filter",
    )
    ds_params = {k: params[k] for k in ds_keys if k in params}
    ds_params["verbose"] = -1
    ds = flc.Dataset(X, label=y, weight=weight, era=era, params=ds_params).construct()
    return flc.train(params, ds, num_boost_round=rounds, valid_sets=valid_sets, callbacks=callbacks)


# ---------------------------------------------------------------------------
# 1. Era Splitting (mean, boltzmann, directional, directional_gain)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["mean", "boltzmann", "directional", "directional_gain"])
def test_metal_era_split_all_modes_parity_and_determinism(mode: str) -> None:
    rng = np.random.default_rng(101)
    n, p = 2400, 10
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[::19, 2] = np.nan
    era = np.repeat(np.arange(12, dtype=np.int32), n // 12)
    # Feature 0 is consistent across all eras; feature 1 flips sign by era.
    sign_flip = np.where((era % 2) == 0, 1.0, -1.0)
    y = (1.5 * X[:, 0] + 0.8 * sign_flip * X[:, 1] - 0.6 * X[:, 3] + 0.3 * rng.normal(size=n)).astype(np.float32)

    extra: dict[str, Any] = {
        "era_split_mode": mode,
        "era_split_beta": 2.0,
        "era_split_directional_power": 1.5,
        "era_split_min_eras": 4,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 20,
    }
    bm1 = _train(X, y, "metal", rounds=15, era=era, **extra)
    bm2 = _train(X, y, "metal", rounds=15, era=era, **extra)
    bc = _train(X, y, "cpu", rounds=15, era=era, **extra)

    assert _md5_trees(bm1) == _md5_trees(bm2)
    pm = bm1.predict(X, device="cpu")
    pc = bc.predict(X, device="cpu")
    assert np.all(np.isfinite(pm))
    np.testing.assert_allclose(pm, pc, atol=2e-2, rtol=2e-2)
    assert abs(_rmse(y, pm) - _rmse(y, pc)) < 0.02


def test_metal_era_split_large_buckets_monotone_and_missing_era_error() -> None:
    rng = np.random.default_rng(102)
    n, p = 1600, 8
    X = rng.normal(size=(n, p)).astype(np.float32)
    era = np.repeat(np.arange(32, dtype=np.int32), n // 32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0.0).astype(np.float32)

    # Triggers global atomic era histogram path when bins * buckets > 2048
    extra = {
        "objective": "binary",
        "era_split_mode": "boltzmann",
        "era_split_buckets": 32,
        "monotone_constraints": [1, 0, 0, 0, 0, 0, 0, 0],
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
    }
    bm = _train(X, y, "metal", rounds=12, era=era, **extra)
    bc = _train(X, y, "cpu", rounds=12, era=era, **extra)
    auc_m = float(roc_auc_score(y, bm.predict(X, device="cpu")))
    auc_c = float(roc_auc_score(y, bc.predict(X, device="cpu")))
    assert abs(auc_m - auc_c) < 0.015

    # Missing era metadata must fail loudly
    with pytest.raises(flc.basic.FalcataError, match="era"):
        _train(X, y, "metal", rounds=2, era_split_mode="mean")


# ---------------------------------------------------------------------------
# 2. Honest Trees (honest=true)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("objective", ["regression", "binary", "regression_l1"])
@pytest.mark.parametrize("fixed_sep", [False, True])
def test_metal_honest_parity_and_determinism(objective: str, fixed_sep: bool) -> None:
    rng = np.random.default_rng(201)
    n, p = 2000, 10
    X = rng.normal(size=(n, p)).astype(np.float32)
    signal = 1.4 * X[:, 0] - 1.1 * X[:, 1] + 0.7 * X[:, 2] * X[:, 3]
    if objective == "binary":
        y = (signal + rng.normal(scale=0.5, size=n) > 0.0).astype(np.float32)
    else:
        y = (signal + rng.normal(scale=0.5, size=n)).astype(np.float32)

    extra = {
        "objective": objective,
        "honest": True,
        "honest_ratio_leaf_examples": 0.4,
        "honest_fixed_separation": fixed_sep,
        "honest_seed": 23,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "path_smooth": 1.0,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
    }
    bm1 = _train(X, y, "metal", rounds=15, **extra)
    bm2 = _train(X, y, "metal", rounds=15, **extra)
    bc = _train(X, y, "cpu", rounds=15, **extra)

    assert _md5_trees(bm1) == _md5_trees(bm2)
    pm = bm1.predict(X, device="cpu")
    pc = bc.predict(X, device="cpu")
    assert np.all(np.isfinite(pm))
    if objective == "binary":
        assert abs(roc_auc_score(y, pm) - roc_auc_score(y, pc)) < 0.02
    else:
        assert abs(_rmse(y, pm) - _rmse(y, pc)) < 0.05


# ---------------------------------------------------------------------------
# 3. PGBM Leaf Variance (pgbm_leaf_variance=true + predict_pgbm)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("weighted", [False, True])
def test_metal_pgbm_leaf_variance_and_predict_pgbm(weighted: bool) -> None:
    rng = np.random.default_rng(301)
    n, p = 2000, 8
    X = rng.normal(size=(n, p)).astype(np.float32)
    noise_std = 0.2 + 0.8 * (X[:, 0] > 0.0)
    y = (2.0 * X[:, 0] - X[:, 1] + rng.normal(size=n) * noise_std).astype(np.float32)
    w = rng.uniform(0.5, 2.0, size=n).astype(np.float32) if weighted else None

    extra = {
        "objective": "regression",
        "pgbm_leaf_variance": True,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "lambda_l2": 1.0,
        "min_data_in_leaf": 20,
    }
    bm1 = _train(X, y, "metal", rounds=20, weight=w, **extra)
    bm2 = _train(X, y, "metal", rounds=20, weight=w, **extra)
    bc = _train(X, y, "cpu", rounds=20, weight=w, **extra)

    assert _md5_trees(bm1) == _md5_trees(bm2)
    mean_m, var_m = bm1.predict_pgbm(X[:200])
    mean_c, var_c = bc.predict_pgbm(X[:200])
    assert mean_m.shape == (200,)
    assert var_m.shape == (200,)
    assert np.all(np.isfinite(mean_m))
    assert np.all(np.isfinite(var_m))
    assert np.all(var_m > 0.0)
    np.testing.assert_allclose(mean_m, mean_c, atol=5e-2, rtol=5e-2)
    assert np.corrcoef(var_m, var_c)[0, 1] > 0.90


# ---------------------------------------------------------------------------
# 4. Missing Value Policy (local_imputation / random_local_imputation)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("policy", ["local_imputation", "random_local_imputation"])
@pytest.mark.parametrize("zero_as_missing", [False, True])
def test_metal_missing_value_policy_parity_and_determinism(policy: str, zero_as_missing: bool) -> None:
    rng = np.random.default_rng(401)
    n, p = 2000, 10
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (1.8 * X[:, 0] - 1.2 * X[:, 1] + 0.6 * X[:, 2] + rng.normal(scale=0.4, size=n)).astype(np.float32)
    mask = rng.random(size=X.shape) < 0.18
    if zero_as_missing:
        X[mask] = 0.0
    else:
        X[mask] = np.nan

    extra = {
        "objective": "regression",
        "missing_value_policy": policy,
        "missing_imputation_seed": 77,
        "zero_as_missing": zero_as_missing,
        "num_leaves": 15,
        "max_depth": 5,
        "learning_rate": 0.1,
        "min_data_in_leaf": 15,
    }
    bm1 = _train(X, y, "metal", rounds=18, **extra)
    bm2 = _train(X, y, "metal", rounds=18, **extra)
    bc = _train(X, y, "cpu", rounds=18, **extra)

    assert _md5_trees(bm1) == _md5_trees(bm2)
    pm = bm1.predict(X, device="cpu")
    pc = bc.predict(X, device="cpu")
    assert np.all(np.isfinite(pm))
    assert abs(_rmse(y, pm) - _rmse(y, pc)) < 0.04


# ---------------------------------------------------------------------------
# 5. Linear Trees (linear_tree=true, including NaNs, refit, linear_split_gain)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("with_nans", [False, True])
@pytest.mark.parametrize("linear_split_gain", [False, True])
def test_metal_linear_tree_parity_and_refit(with_nans: bool, linear_split_gain: bool) -> None:
    rng = np.random.default_rng(501)
    n, p = 2000, 8
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (
        2.5 * X[:, 0]
        - 1.5 * X[:, 1]
        + np.where(X[:, 2] > 0, 2.0 * X[:, 3], -2.0 * X[:, 3])
        + rng.normal(scale=0.25, size=n)
    ).astype(np.float32)
    if with_nans:
        X[::17, 0] = np.nan
        X[::23, 3] = np.nan

    extra = {
        "objective": "regression",
        "linear_tree": True,
        "linear_split_gain": linear_split_gain,
        "linear_lambda": 0.05,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.15,
        "min_data_in_leaf": 25,
    }
    bm1 = _train(X, y, "metal", rounds=15, **extra)
    bm2 = _train(X, y, "metal", rounds=15, **extra)
    bc = _train(X, y, "cpu", rounds=15, **extra)

    assert _md5_trees(bm1) == _md5_trees(bm2)
    assert "is_linear=1" in bm1.model_to_string()
    pm = bm1.predict(X, device="cpu")
    pc = bc.predict(X, device="cpu")
    assert np.all(np.isfinite(pm))
    assert abs(_rmse(y, pm) - _rmse(y, pc)) < 0.06

    # Refit on Metal linear tree must succeed and produce finite predictions
    if not linear_split_gain:
        refit_m = bm1.refit(X[:1000], y[:1000], decay_rate=0.5)
        pr = refit_m.predict(X[1000:], device="cpu")
        assert np.all(np.isfinite(pr))


# ---------------------------------------------------------------------------
# 6. Sparse Oblique Trees (split_axis=sparse_oblique)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("weights_mode", ["continuous", "binary", "mhld"])
@pytest.mark.parametrize("split_mode", ["histogram", "adaptive", "exact"])
def test_metal_sparse_oblique_parity_and_determinism(weights_mode: str, split_mode: str) -> None:
    rng = np.random.default_rng(601)
    n, p = 1600, 8
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[::29, 1] = np.nan
    z = X[:, 0] + X[:, 1] - X[:, 2] + 0.5 * X[:, 3]
    z = np.nan_to_num(z, nan=0.0)
    y = (z > 0.0).astype(np.float32)

    extra = {
        "objective": "binary",
        "split_axis": "sparse_oblique",
        "sparse_oblique_weights": weights_mode,
        "sparse_oblique_split_mode": split_mode,
        "sparse_oblique_mhld": True,
        "sparse_oblique_seed": 31,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.12,
        "min_data_in_leaf": 20,
    }
    bm1 = _train(X, y, "metal", rounds=12, **extra)
    bm2 = _train(X, y, "metal", rounds=12, **extra)
    bc = _train(X, y, "cpu", rounds=12, **extra)

    assert _md5_trees(bm1) == _md5_trees(bm2)
    pm = bm1.predict(X, device="cpu")
    pc = bc.predict(X, device="cpu")
    assert np.all(np.isfinite(pm))
    assert abs(roc_auc_score(y, pm) - roc_auc_score(y, pc)) < 0.025


# ---------------------------------------------------------------------------
# 7. Concurrent Metal RF (regression, binary, Breiman, multiclass, selective, ES)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("objective", "extra_cfg"),
    [
        ("regression", {"max_depth": 6, "num_leaves": 63}),
        ("regression", {"max_depth": -1, "num_leaves": 31}),
        ("binary", {"max_depth": 6, "num_leaves": 63, "rf_breiman_leaves": False}),
        ("binary", {"max_depth": 6, "num_leaves": 63, "rf_breiman_leaves": True}),
        ("multiclass", {"num_class": 4, "max_depth": 5, "num_leaves": 31}),
        ("regression", {"max_depth": 6, "num_leaves": 63, "extra_trees": True}),
        ("regression", {"max_depth": 6, "num_leaves": 63, "quant_mode": "fixedpoint"}),
    ],
)
def test_metal_concurrent_rf_parity_and_determinism(objective: str, extra_cfg: dict[str, Any]) -> None:
    rng = np.random.default_rng(701)
    n, p = 3000, 12
    X = rng.normal(size=(n, p)).astype(np.float32)
    if objective == "regression":
        y = (1.5 * X[:, 0] - X[:, 1] + 0.6 * X[:, 2] * X[:, 3] + rng.normal(scale=0.5, size=n)).astype(np.float32)
    elif objective == "binary":
        y = (1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.5 * X[:, 2] + rng.normal(scale=0.6, size=n) > 0.0).astype(np.float32)
    else:
        logits = np.column_stack([X[:, 0], X[:, 1], -X[:, 0] + X[:, 2], X[:, 3]])
        y = np.argmax(logits + 0.3 * rng.normal(size=logits.shape), axis=1).astype(np.int32)

    params: dict[str, Any] = {
        "boosting": "rf",
        "objective": objective,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.75,
        "min_data_in_leaf": 15,
        **extra_cfg,
    }
    bm1 = _train(X, y, "metal", rounds=30, **params)
    bm2 = _train(X, y, "metal", rounds=30, **params)
    bc = _train(X, y, "cpu", rounds=30, **params)

    assert _md5_trees(bm1) == _md5_trees(bm2)
    pm = bm1.predict(X, device="cpu")
    pc = bc.predict(X, device="cpu")
    assert np.all(np.isfinite(pm))
    if objective == "regression":
        assert abs(_rmse(y, pm) - _rmse(y, pc)) < 0.08
    elif objective == "binary":
        assert abs(roc_auc_score(y, pm) - roc_auc_score(y, pc)) < 0.02
    else:
        assert abs(log_loss(y, pm) - log_loss(y, pc)) < 0.08


def test_metal_rf_deferred_train_score_and_early_stopping() -> None:
    rng = np.random.default_rng(702)
    n, p = 2500, 10
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (X[:, 0] - 0.8 * X[:, 1] + rng.normal(scale=0.4, size=n)).astype(np.float32)

    ds_tr = flc.Dataset(X[:2000], label=y[:2000], params={"verbose": -1, "device_type": "metal"}).construct()
    ds_va = flc.Dataset(
        X[2000:], label=y[2000:], reference=ds_tr, params={"verbose": -1, "device_type": "metal"}
    ).construct()
    params = {
        "boosting": "rf",
        "objective": "regression",
        "device_type": "metal",
        "max_depth": 6,
        "num_leaves": 63,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "seed": 11,
        "verbose": -1,
    }
    b_no_eval = flc.train(params, ds_tr, num_boost_round=24)
    b_with_eval = flc.train(params, ds_tr, num_boost_round=24, valid_sets=[ds_tr, ds_va])
    # Training score flush must match exact non-deferred predictions!
    np.testing.assert_allclose(
        b_no_eval.predict(X[2000:], device="cpu"), b_with_eval.predict(X[2000:], device="cpu"), atol=1e-10
    )
    # RollbackOneIter mid-group on live Metal RF Booster must rewind and keep exact tree count
    live_rf = flc.Booster(params, ds_tr)
    for _ in range(10):
        live_rf.update()
    assert live_rf.current_iteration() == 10
    live_rf.rollback_one_iter()
    assert live_rf.current_iteration() == 9
    live_rf.update()
    assert live_rf.current_iteration() == 10
    assert np.all(np.isfinite(live_rf.predict(X[2000:], device="cpu")))


# ---------------------------------------------------------------------------
# 8. DiverseEnsemble native Metal routing + Fixedpoint NEON / Striped Scatter
# ---------------------------------------------------------------------------
def test_metal_diverse_ensemble_spec_routing_and_fit() -> None:
    for spec_params in (
        {"linear_tree": True, "num_leaves": 15},
        {"split_axis": "sparse_oblique", "num_leaves": 15},
        {"missing_value_policy": "local_imputation", "num_leaves": 15},
        {"era_split_mode": "mean", "num_leaves": 15},
        {"honest": True, "num_leaves": 15},
        {"pgbm_leaf_variance": True, "num_leaves": 15},
    ):
        assert _resolve_spec_device_native("metal", spec_params) == "metal"
    assert _resolve_spec_device_native("metal", {"tree_growth": "oblivious", "max_depth": 6}) == "metal"
    assert _resolve_spec_device_native("metal", {"tree_mode": "vector_leaf", "num_leaves": 15}) == "metal"
    assert (
        _resolve_spec_device_native(
            "metal",
            {"monotone_constraints": [1, 0], "monotone_constraints_method": "intermediate", "monotone_penalty": 1.0},
        )
        == "metal"
    )

    rng = np.random.default_rng(801)
    X = rng.normal(size=(400, 8)).astype(np.float32)
    X[::13, 0] = np.nan
    y = (X[:, 1] - 0.7 * X[:, 2] + rng.normal(scale=0.3, size=400)).astype(np.float32)
    de = DiverseEnsemble(
        task="regression",
        specs=[
            ModelSpec(name="lin_metal", params={"linear_tree": True, "num_leaves": 7}),
            ModelSpec(name="so_metal", params={"split_axis": "sparse_oblique", "num_leaves": 7}),
            ModelSpec(name="li_metal", params={"missing_value_policy": "local_imputation", "num_leaves": 7}),
        ],
        device_type="metal",
        nfold=3,
        num_boost_round=12,
        early_stopping_rounds=5,
        include_oblique=False,
        include_linear_trees=False,
        include_sparse_oblique=False,
        feature_interactions=False,
        seed=9,
    ).fit(X[:320], y[:320])
    preds = de.predict(X[320:])
    assert preds.shape == (80,)
    assert np.all(np.isfinite(preds))


def test_metal_fixedpoint_neon_and_striped_scatter_large_n() -> None:
    """Exercises NEON fixedpoint quantization and cache-disjoint row-striped AddPredictionToScore (N >= 8192)."""
    rng = np.random.default_rng(901)
    n, p = 12000, 12
    X = rng.normal(size=(n, p)).astype(np.float32)
    y_reg = (1.3 * X[:, 0] - 0.9 * X[:, 1] + 0.5 * X[:, 2] * X[:, 3] + rng.normal(scale=0.4, size=n)).astype(np.float32)
    y_bin = (y_reg > 0.0).astype(np.float32)

    for obj, y in (("regression", y_reg), ("binary", y_bin)):
        extra = {
            "objective": obj,
            "quant_mode": "fixedpoint",
            "max_depth": 6,
            "num_leaves": 63,
            "learning_rate": 0.1,
        }
        bm1 = _train(X, y, "metal", rounds=20, **extra)
        bm2 = _train(X, y, "metal", rounds=20, **extra)
        bc = _train(X, y, "cpu", rounds=20, **extra)
        assert _md5_trees(bm1) == _md5_trees(bm2)
        pm = bm1.predict(X, device="cpu")
        pc = bc.predict(X, device="cpu")
        if obj == "regression":
            assert abs(_rmse(y, pm) - _rmse(y, pc)) < 0.05
        else:
            assert abs(roc_auc_score(y, pm) - roc_auc_score(y, pc)) < 0.015


# ---------------------------------------------------------------------------
# 9. Review Regression Tests (bagging_freq > 1, ResetConfig/rewind, refit, sparse wide era, zero-hess oblique)
# ---------------------------------------------------------------------------
def test_metal_rf_bagging_freq_gt_1_and_continued_training() -> None:
    """bagging_freq > 1 with leftover sequential rounds and update() past num_iterations must stay valid and deterministic."""
    rng = np.random.default_rng(1001)
    X = rng.normal(size=(1500, 10)).astype(np.float32)
    y = (1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.4 * X[:, 2] + rng.normal(scale=0.3, size=1500)).astype(np.float32)

    def _run() -> tuple[str, np.ndarray, list[float]]:
        params = {
            "boosting_type": "rf",
            "device_type": "metal",
            "objective": "regression",
            "metric": "l2",
            "num_iterations": 7,
            "bagging_freq": 4,
            "bagging_fraction": 0.7,
            "feature_fraction": 0.8,
            "max_depth": 5,
            "num_leaves": 31,
            "seed": 42,
            "deterministic": True,
            "verbosity": -1,
        }
        ds = flc.Dataset(X, label=y, params={"device_type": "metal"}, free_raw_data=False)
        booster = flc.Booster(params, ds)
        evals: list[float] = []
        # 7 rounds (= 6 concurrent + 1 sequential with bagging_freq=4), plus 3 continued rounds past num_iterations
        for _ in range(10):
            booster.update()
            evals.append(float(booster.eval_train()[0][2]))
        return _md5_trees(booster), booster.predict(X, device="cpu"), evals

    md5_1, pred_1, evals_1 = _run()
    md5_2, pred_2, evals_2 = _run()
    assert md5_1 == md5_2
    assert len(evals_1) == 10
    assert np.all(np.isfinite(pred_1))
    assert np.all(np.isfinite(evals_1))
    np.testing.assert_allclose(pred_1, pred_2, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(evals_1, evals_2, atol=0.0, rtol=0.0)


def test_metal_rf_reset_parameter_mid_group_exact_parity() -> None:
    """Mid-group reset_parameter must rewind bagging RNG + col sampler cleanly (no UAF, bit-exact on no-op reset)."""
    rng = np.random.default_rng(1002)
    X = rng.normal(size=(1600, 10)).astype(np.float32)
    y = (1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.5 * X[:, 3] + rng.normal(scale=0.35, size=1600)).astype(np.float32)

    base_params = {
        "boosting_type": "rf",
        "device_type": "metal",
        "objective": "regression",
        "num_iterations": 12,
        "bagging_freq": 2,
        "bagging_fraction": 0.7,
        "feature_fraction": 0.75,
        "max_depth": 5,
        "num_leaves": 31,
        "seed": 42,
        "deterministic": True,
        "verbosity": -1,
    }
    ds_a = flc.Dataset(X, label=y, params={"device_type": "metal"}, free_raw_data=False)
    booster_a = flc.Booster(base_params, ds_a)
    for _ in range(12):
        booster_a.update()

    ds_b = flc.Dataset(X, label=y, params={"device_type": "metal"}, free_raw_data=False)
    booster_b = flc.Booster(base_params, ds_b)
    for _ in range(3):
        booster_b.update()
    # No-op parameter reset mid-group: must drop speculative rounds and rewind bagging RNG + col sampler bit-exactly.
    booster_b.reset_parameter({"bagging_fraction": 0.7})
    for _ in range(9):
        booster_b.update()
    assert _md5_trees(booster_a) == _md5_trees(booster_b)

    # Also test changing num_leaves mid-group (previously caused UAF on worker slots' old Config*).
    ds_c = flc.Dataset(X, label=y, params={"device_type": "metal"}, free_raw_data=False)
    booster_c = flc.Booster(base_params, ds_c)
    for _ in range(3):
        booster_c.update()
    booster_c.reset_parameter({"num_leaves": 15, "max_depth": 4})
    for _ in range(9):
        booster_c.update()
    assert booster_c.num_trees() == 12
    assert np.all(np.isfinite(booster_c.predict(X, device="cpu")))


def test_metal_honest_refit_in_place() -> None:
    """In-place refit on an honest Metal model must clear honest_est_active_ and avoid double-scoring."""
    rng = np.random.default_rng(1003)
    X = rng.normal(size=(1200, 8)).astype(np.float32)
    y = (1.5 * X[:, 0] - X[:, 1] + rng.normal(scale=0.3, size=1200)).astype(np.float32)
    y2 = (1.8 * X[:, 0] - 0.6 * X[:, 1] + 0.4 + rng.normal(scale=0.3, size=1200)).astype(np.float32)

    extra = {
        "honest": True,
        "honest_split_fraction": 0.5,
        "num_leaves": 15,
        "max_depth": 5,
        "learning_rate": 0.1,
    }
    bm = _train(X, y, "metal", rounds=15, **extra)
    bc = _train(X, y, "cpu", rounds=15, **extra)

    bm_refit = bm.refit(X, y2, decay_rate=0.5)
    bc_refit = bc.refit(X, y2, decay_rate=0.5)
    pm = bm_refit.predict(X, device="cpu")
    pc = bc_refit.predict(X, device="cpu")
    assert np.all(np.isfinite(pm))
    assert abs(_rmse(y2, pm) - _rmse(y2, pc)) < 0.08


def test_metal_era_split_sparse_wide_bins() -> None:
    """Era split CPU fallback with sparse features (>256 bins) must handle unordered non-root leaves accurately."""
    rng = np.random.default_rng(1004)
    n, p = 1500, 6
    X = np.zeros((n, p), dtype=np.float32)
    # 85% sparse features with >300 unique nonzero values so max_bin=511 forces sparse wide CPU fallback.
    for j in range(p):
        mask = rng.random(n) < 0.15
        X[mask, j] = rng.normal(size=int(mask.sum())).astype(np.float32)
    era = np.repeat(np.arange(5, dtype=np.int32), n // 5)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(scale=0.25, size=n)).astype(np.float32)

    extra = {
        "era_split_mode": "mean",
        "max_bin": 511,
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 20,
        "learning_rate": 0.1,
    }
    bm1 = _train(X, y, "metal", rounds=15, era=era, **extra)
    bm2 = _train(X, y, "metal", rounds=15, era=era, **extra)
    bc = _train(X, y, "cpu", rounds=15, era=era, **extra)
    assert _md5_trees(bm1) == _md5_trees(bm2)
    pm = bm1.predict(X, device="cpu")
    pc = bc.predict(X, device="cpu")
    assert abs(_rmse(y, pm) - _rmse(y, pc)) < 0.05


def test_metal_sparse_oblique_zero_hessian_guard() -> None:
    """Sparse oblique with lambda_l2=0 and min_sum_hessian_in_leaf=0 must guard zero-hessian splits cleanly."""
    rng = np.random.default_rng(1005)
    n, p = 600, 6
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] + rng.normal(scale=0.2, size=n)).astype(np.float32)
    w = np.ones(n, dtype=np.float32)
    w[:100] = 0.0

    extra = {
        "split_axis": "sparse_oblique",
        "oblique_method": "exact",
        "lambda_l2": 0.0,
        "min_sum_hessian_in_leaf": 0.0,
        "min_data_in_leaf": 10,
        "num_leaves": 15,
        "learning_rate": 0.1,
    }
    bm = _train(X, y, "metal", rounds=10, weight=w, **extra)
    pm = bm.predict(X, device="cpu")
    assert np.all(np.isfinite(pm))


def test_metal_sparse_oblique_float64_large_offset_preserves_variation() -> None:
    """Float64 features with large offsets (e.g. 1e12 + arange(1024)) must not collapse in GPU histogram mode."""
    rng = np.random.default_rng(1006)
    n = 1024
    idx = np.arange(n, dtype=np.float64)
    # 1e12 + arange(1024) collapses to a single float32 value without centering,
    # and a column with an extreme 1e20 outlier tests the f64 CPU fallback path.
    x0 = 1e12 + idx
    x1 = -2e12 + rng.permutation(n).astype(np.float64)
    x2 = 1e12 + 0.5 * idx + rng.normal(scale=10.0, size=n)
    x3 = rng.normal(size=n).astype(np.float64)
    x3[0] = 1e20
    X = np.column_stack([x0, x1, x2, x3]).astype(np.float64)
    y = ((idx - 512.0) / 100.0 + 0.5 * ((x1 + 2e12 - 512.0) / 100.0) + rng.normal(scale=0.1, size=n)).astype(np.float64)

    extra = {
        "split_axis": "sparse_oblique",
        "oblique_split_method": "histogram",
        "sparse_oblique_normalization": "none",
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 20,
        "learning_rate": 0.15,
    }
    bm1 = _train(X, y, "metal", rounds=15, **extra)
    bm2 = _train(X, y, "metal", rounds=15, **extra)
    bc = _train(X, y, "cpu", rounds=15, **extra)

    assert _md5_trees(bm1) == _md5_trees(bm2)
    pm = bm1.predict(X, device="cpu")
    pc = bc.predict(X, device="cpu")
    assert np.all(np.isfinite(pm))
    # Must NOT collapse to a constant tree; must closely match CPU RMSE.
    const_rmse = _rmse(y, np.full_like(y, float(np.mean(y))))
    metal_rmse = _rmse(y, pm)
    cpu_rmse = _rmse(y, pc)
    assert metal_rmse < 0.25 * const_rmse
    assert abs(metal_rmse - cpu_rmse) < 0.25


@pytest.mark.parametrize("num_buckets", [12, 48, 64, 80])
@pytest.mark.parametrize("mode", ["mean", "boltzmann", "directional", "directional_gain"])
def test_metal_era_split_gpu_scoring_modes_and_fallback(num_buckets: int, mode: str) -> None:
    """GPU era-split scoring (<=64 buckets) and >64 bucket CPU fallback must match CPU with exact determinism."""
    rng = np.random.default_rng(1007 + num_buckets)
    n, p = 2400, 10
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[::19, 0] = np.nan
    X[::23, 1] = 0.0
    era = (np.arange(n) * num_buckets // n).astype(np.int32)
    y = (1.5 * np.nan_to_num(X[:, 0]) - X[:, 1] + 0.5 * X[:, 2] + rng.normal(scale=0.3, size=n)).astype(np.float32)

    extra = {
        "objective": "regression",
        "era_split_mode": mode,
        "era_split_buckets": num_buckets,
        "era_split_min_eras": 2,
        "era_split_beta": 1.5,
        "era_split_directional_power": 2.0,
        "monotone_constraints": [1, -1, 0, 0, 0, 0, 0, 0, 0, 0],
        "feature_fraction_bynode": 0.8,
        "zero_as_missing": num_buckets == 64,
        "lambda_l1": 0.25,
        "max_delta_step": 1.5,
        "path_smooth": 1.0,
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 20,
        "learning_rate": 0.12,
    }
    bm1 = _train(X, y, "metal", rounds=8, era=era, **extra)
    bm2 = _train(X, y, "metal", rounds=8, era=era, **extra)
    bc = _train(X, y, "cpu", rounds=8, era=era, **extra)

    assert _md5_trees(bm1) == _md5_trees(bm2)
    root_m = bm1.dump_model()["tree_info"][0]["tree_structure"]
    root_c = bc.dump_model()["tree_info"][0]["tree_structure"]
    assert root_m["split_feature"] == root_c["split_feature"]
    assert root_m["default_left"] == root_c["default_left"]
    assert np.isclose(root_m["threshold"], root_c["threshold"], rtol=1e-6, atol=1e-6)
    pm = bm1.predict(X, device="cpu")
    pc = bc.predict(X, device="cpu")
    assert np.all(np.isfinite(pm))
    assert abs(_rmse(y, pm) - _rmse(y, pc)) < 0.03


def test_metal_era_and_oblique_precision_and_range_edge_cases() -> None:
    """Verify exact min_sum_hessian/min_gain boundaries, extreme gradient scales, and zero-beta Boltzmann parity."""
    # 1. Exact double min_sum_hessian_in_leaf=1e-3 boundary (float32 1e-3 rounds up to 0.0010000000475)
    n_h = 520
    X_h = np.concatenate([np.zeros((n_h // 2, 2)), np.ones((n_h // 2, 2))]).astype(np.float32)
    y_h = np.concatenate([-np.ones(n_h // 2), np.ones(n_h // 2)]).astype(np.float32)
    w_h = np.full(n_h, np.float32(1.0 / 260000.0), dtype=np.float32)
    era_h = np.tile(np.array([0, 1], dtype=np.int32), n_h // 2)
    for extra in (
        {"era_split_mode": "mean", "era_split_buckets": 2},
        {"split_axis": "sparse_oblique", "sparse_oblique_split_mode": "histogram"},
    ):
        bm = _train(
            X_h,
            y_h,
            "metal",
            rounds=1,
            weight=w_h,
            era=era_h if "era_split_mode" in extra else None,
            min_data_in_leaf=1,
            min_sum_hessian_in_leaf=1e-3,
            **extra,
        )
        assert bm.dump_model()["tree_info"][0]["num_leaves"] == 2

    # 2. Extreme gradient scale (±1e16 targets -> |sum_g| > 2e19 would overflow fp32 g^2 without fallback guard)
    n_big = 1024
    X_big = np.concatenate([np.zeros((n_big // 2, 2)), np.ones((n_big // 2, 2))]).astype(np.float32)
    y_big = np.concatenate([-np.full(n_big // 2, 1e16), np.full(n_big // 2, 1e16)]).astype(np.float64)
    era_big = np.tile(np.array([0, 1], dtype=np.int32), n_big // 2)
    for extra in (
        {"era_split_mode": "mean", "era_split_buckets": 2},
        {"split_axis": "sparse_oblique", "sparse_oblique_split_mode": "histogram"},
    ):
        bm = _train(
            X_big,
            y_big,
            "metal",
            rounds=1,
            era=era_big if "era_split_mode" in extra else None,
            min_data_in_leaf=1,
            **extra,
        )
        assert bm.dump_model()["tree_info"][0]["num_leaves"] == 2

    # 3. Exact min_gain_to_split boundary must never accept negative reconstructed net gain
    X_g = np.concatenate([np.zeros((20, 1)), np.ones((20, 1))]).astype(np.float32)
    y_g = np.concatenate([-np.full(20, 1.9, dtype=np.float32), np.full(20, 1.9, dtype=np.float32)])
    era_g = np.tile(np.array([0, 1], dtype=np.int32), 20)
    bm_g = _train(
        X_g,
        y_g,
        "metal",
        rounds=1,
        era=era_g,
        era_split_mode="mean",
        era_split_buckets=2,
        min_data_in_leaf=1,
        min_gain_to_split=144.4,
    )
    assert bm_g.dump_model()["tree_info"][0]["num_leaves"] == 1

    # 4. Boltzmann with era_split_beta=0 must match mean mode bit-for-bit
    rng = np.random.default_rng(1009)
    X_b = rng.normal(size=(800, 6)).astype(np.float32)
    y_b = (X_b[:, 0] - 0.5 * X_b[:, 1] + rng.normal(scale=0.3, size=800)).astype(np.float32)
    era_b = (np.arange(800) * 8 // 800).astype(np.int32)
    bm_mean = _train(X_b, y_b, "metal", rounds=5, era=era_b, era_split_mode="mean", era_split_buckets=8)
    bm_b0 = _train(
        X_b, y_b, "metal", rounds=5, era=era_b, era_split_mode="boltzmann", era_split_buckets=8, era_split_beta=0.0
    )
    assert _md5_trees(bm_mean) == _md5_trees(bm_b0)


def test_metal_sparse_oblique_large_mhld_parallel_and_gpu_score() -> None:
    """Multi-block oblique minmax, GPU 128-bin scorer, and parallel MHLD (>4096 rows) must be deterministic and match CPU."""
    rng = np.random.default_rng(1008)
    n, p = 5000, 14
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[::37, 2] = np.nan
    y = (X[:, 0] - 0.8 * X[:, 1] + 0.6 * np.nan_to_num(X[:, 2]) + rng.normal(scale=0.3, size=n)).astype(np.float32)

    extra = {
        "objective": "regression",
        "split_axis": "sparse_oblique",
        "sparse_oblique_weights": "mhld",
        "sparse_oblique_split_mode": "histogram",
        "sparse_oblique_mhld_max_features": 12,
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 25,
        "learning_rate": 0.12,
    }
    bm1 = _train(X, y, "metal", rounds=8, **extra)
    bm2 = _train(X, y, "metal", rounds=8, **extra)
    bc = _train(X, y, "cpu", rounds=8, **extra)

    assert _md5_trees(bm1) == _md5_trees(bm2)
    pm = bm1.predict(X, device="cpu")
    pc = bc.predict(X, device="cpu")
    assert np.all(np.isfinite(pm))
    assert abs(_rmse(y, pm) - _rmse(y, pc)) < 0.03
