# coding: utf-8
"""Regression tests for issues #1560 and #1567-#1571."""

import ctypes
import os
import re
import time

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_val_score

import falcata as flc
from falcata.impute import MissForestImputer
from falcata.irf import IterativeRandomForest
from falcata.multilabel import (
    FalcataClassifierChain,
    FalcataClassifierChainEnsemble,
    MultiOutputFalcataClassifier,
    MultiOutputFalcataRegressor,
    VectorLeafMultiLabelClassifier,
)

_REQUIRES_CUDA = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="requires CUDA-enabled Falcata")


# =============================================================================
# #1560: DART keeps starting score out of dropout; refit stays finite & accurate
# =============================================================================


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
@pytest.mark.parametrize("xgboost_dart_mode", [False, True])
def test_1560_dart_poisson_training_and_refit(device, xgboost_dart_mode):
    x = np.repeat([0.0, 1.0], 32)
    y = 1000.0 + 100.0 * x
    params = {
        "objective": "poisson",
        "boosting": "dart",
        "drop_rate": 1.0,
        "skip_drop": 0.0,
        "xgboost_dart_mode": xgboost_dart_mode,
        "num_leaves": 2,
        "learning_rate": 0.1,
        "device_type": device,
        "verbosity": -1,
    }
    bst = flc.train(params, flc.Dataset(x[:, None], y, params=params), num_boost_round=2)
    preds = bst.predict([[0.0], [1.0]])
    assert np.isfinite(preds).all()
    # Starting score (~log(1050)) must not be dropped: predictions stay close to labels 1000..1100
    assert np.all((preds > 900.0) & (preds < 1200.0)), f"unexpected DART poisson preds: {preds}"
    # First tree preserves lr * prod(k/(k+1)) so refit keeps the exact dropout-scaled step weight
    expected_t0_shrink = 0.1 * (1.0 / (1.0 + (0.1 if xgboost_dart_mode else 1.0)))
    assert bst.dump_model()["tree_info"][0]["shrinkage"] == pytest.approx(expected_t0_shrink)

    for decay in (0.0, 0.5, 0.9):
        refit = bst.refit(x[:, None], y, decay_rate=decay)
        rpreds = refit.predict([[0.0], [1.0]])
        assert np.isfinite(rpreds).all(), f"non-finite refit preds for decay={decay}: {rpreds}"
        assert np.all((rpreds > 900.0) & (rpreds < 1200.0)), f"unexpected refit preds for decay={decay}: {rpreds}"
    # Zero-decay refit on the same data reproduces tree 0 exactly (even after save/reload)
    reloaded = flc.Booster(model_str=bst.model_to_string())
    for model in (bst, reloaded):
        refit0 = model.refit(x[:, None], y, decay_rate=0.0)
        np.testing.assert_allclose(
            refit0.predict([[0.0], [1.0]], start_iteration=0, num_iteration=1, raw_score=True),
            bst.predict([[0.0], [1.0]], start_iteration=0, num_iteration=1, raw_score=True),
            rtol=1e-6,
            atol=1e-6,
        )


def test_1560_dart_first_tree_dropout_weight_shift_invariance():
    """Shifting labels by a constant must leave centered DART zero-decay refit predictions identical."""
    x = np.repeat([0.0, 1.0], 32)
    y_centered = np.where(x == 0.0, -1.0, 1.0)
    y_shifted = y_centered + 10.0
    params = {
        "objective": "regression",
        "boosting": "dart",
        "drop_rate": 1.0,
        "skip_drop": 0.0,
        "num_leaves": 2,
        "learning_rate": 0.1,
        "device_type": "cpu",
        "verbosity": -1,
    }
    b0 = flc.train(params, flc.Dataset(x[:, None], y_centered, params=params), num_boost_round=2)
    b10 = flc.train(params, flc.Dataset(x[:, None], y_shifted, params=params), num_boost_round=2)
    p0 = b0.refit(x[:, None], y_centered, decay_rate=0.0).predict([[0.0], [1.0]])
    p10 = b10.refit(x[:, None], y_shifted, decay_rate=0.0).predict([[0.0], [1.0]]) - 10.0
    np.testing.assert_allclose(p10, p0, rtol=1e-6, atol=1e-6)


def test_1560_dart_shuffle_models_tracks_init_bias():
    """Calling shuffle_models() and continuing DART training must keep init bias on the moved tree."""
    x = np.repeat([0.0, 1.0], 32)
    y = 100.0 + np.where(x == 0.0, -1.0, 1.0)
    params = {
        "objective": "regression",
        "boosting": "dart",
        "uniform_drop": True,
        "max_drop": 1,
        "drop_rate": 1.0,
        "skip_drop": 0.0,
        "num_leaves": 2,
        "learning_rate": 0.1,
        "device_type": "cpu",
        "verbosity": -1,
    }
    dtrain = flc.Dataset(x[:, None], y, params=params)
    bst = flc.Booster(params, dtrain)
    bst.update()
    bst.update()
    bst.shuffle_models()
    bst.update()
    mean_pred = float(np.mean(bst.predict(x[:, None])))
    assert abs(mean_pred - 100.0) < 0.5, f"shuffle_models corrupted DART init bias: mean={mean_pred}"


def _refit_inplace(bst: flc.Booster, X: np.ndarray, decay_rate: float = 0.0) -> None:
    bst.reset_parameter({"refit_decay_rate": decay_rate})
    leaves = np.ascontiguousarray(bst.predict(X, pred_leaf=True), dtype=np.int32)
    if leaves.ndim == 1:
        leaves = leaves[:, None]
    rc = flc.basic._LIB.FLC_BoosterRefit(
        bst._handle,
        leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(leaves.shape[0]),
        ctypes.c_int32(leaves.shape[1]),
    )
    assert rc == 0, flc.basic._decode_native_text(flc.basic._LIB.FLC_GetLastError())


def test_1560_dart_inplace_refit_refreshes_init_bias():
    """In-place C API refit must update DART's stored initial bias before subsequent dropout updates."""
    x = np.repeat([0.0, 1.0], 32)
    y = np.concatenate([np.full(32, 10.0), np.full(32, 190.0)])
    params = {
        "objective": "regression",
        "boosting": "dart",
        "drop_rate": 1.0,
        "skip_drop": 0.0,
        "num_leaves": 2,
        "learning_rate": 0.1,
        "device_type": "cpu",
        "verbosity": -1,
    }
    dtrain = flc.Dataset(x[:, None], y, params=params)
    bst = flc.Booster(params, dtrain)
    # Train tree 0 with only the first 32 rows active (mean 10)
    mask = np.array([1] * 32 + [0] * 32, dtype=np.uint8)
    bst.set_row_mult(mask)
    bst.update()
    # Clear mask and refit in-place over all rows (mean 100)
    bst.set_row_mult(None)
    _refit_inplace(bst, x[:, None], decay_rate=0.0)
    assert abs(float(np.mean(bst.predict(x[:, None]))) - 100.0) < 2.0
    # Next DART update drops tree 0: must subtract/restore 100, not stale 10
    bst.update()
    mean_after = float(np.mean(bst.predict(x[:, None])))
    assert abs(mean_after - 100.0) < 5.0, f"stale init bias after in-place refit: mean={mean_after}"


@pytest.mark.parametrize("objective", ["fair", "huber", "quantile", "regression_l1", "mape"])
def test_1560_dart_refit_non_l2_objectives(objective):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 5))
    y = 10.0 + X[:, 0] * 2.0 + X[:, 1] * 0.5 + rng.normal(scale=0.5, size=600)
    params = {
        "objective": objective,
        "boosting": "dart",
        "num_leaves": 7,
        "learning_rate": 0.1,
        "drop_seed": 42,
        "device_type": "cpu",
        "verbosity": -1,
    }
    bst = flc.train(params, flc.Dataset(X, y, params=params), num_boost_round=30)
    train_mae = float(np.mean(np.abs(bst.predict(X) - y)))
    for decay in (0.9, 0.0):
        refit = bst.refit(X, y, decay_rate=decay)
        rpreds = refit.predict(X)
        assert np.isfinite(rpreds).all()
        refit_mae = float(np.mean(np.abs(rpreds - y)))
        assert refit_mae < max(train_mae * 1.5, train_mae + 0.3), (
            f"objective={objective} decay={decay}: refit MAE {refit_mae:.4f} much worse than train MAE {train_mae:.4f}"
        )


def test_1560_dart_legacy_rescaled_first_tree_refit():
    """Refit on a legacy 1.4.0-style DART model whose first tree has non-unit shrinkage still starts from average."""
    x = np.repeat([0.0, 1.0], 32)
    y = 1000.0 + 100.0 * x
    params = {
        "objective": "poisson",
        "boosting": "dart",
        "drop_rate": 0.0,
        "skip_drop": 1.0,
        "num_leaves": 2,
        "learning_rate": 0.1,
        "device_type": "cpu",
        "verbosity": -1,
    }
    bst = flc.train(params, flc.Dataset(x[:, None], y, params=params), num_boost_round=2)
    model_str = bst.model_to_string()
    # Simulate a legacy 1.4.0 DART model where tree 0 had shrinkage scaled to 0.5 without learning_rate
    tree0_old = re.search(r"(Tree=0[\s\S]*?)(?=\nTree=1)", model_str)
    assert tree0_old is not None
    t0_old_s = tree0_old.group(1)
    t0_new_s = re.sub(r"shrinkage=[^\n]+", "shrinkage=0.5", t0_old_s, count=1)
    assert t0_new_s != t0_old_s
    delta = len(t0_new_s.encode("utf-8")) - len(t0_old_s.encode("utf-8"))
    legacy_str = model_str.replace(t0_old_s, t0_new_s, 1)
    m_sizes = re.search(r"(tree_sizes=)(\d+)(.*)", legacy_str)
    assert m_sizes is not None
    legacy_str = (
        legacy_str[: m_sizes.start()]
        + f"{m_sizes.group(1)}{int(m_sizes.group(2)) + delta}{m_sizes.group(3)}"
        + legacy_str[m_sizes.end() :]
    )
    legacy = flc.Booster(model_str=legacy_str)
    refit = legacy.refit(x[:, None], y, decay_rate=0.0)
    rpreds = refit.predict([[0.0], [1.0]])
    assert np.isfinite(rpreds).all()
    assert np.all((rpreds > 900.0) & (rpreds < 1200.0))
    # Verify learning_rate (0.1) is applied alongside the legacy 0.5 dropout scale (effective step 0.05, not 0.5)
    t0_refit_raw = refit.predict([[0.0], [1.0]], start_iteration=0, num_iteration=1, raw_score=True)
    t0_orig_raw = bst.predict([[0.0], [1.0]], start_iteration=0, num_iteration=1, raw_score=True)
    refit_spread = abs(float(t0_refit_raw[1] - t0_refit_raw[0]))
    orig_spread = abs(float(t0_orig_raw[1] - t0_orig_raw[0]))
    assert refit_spread == pytest.approx(0.5 * orig_spread, rel=1e-4)


def test_1560_dart_rollback_and_clone_preserve_init_bias():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(200, 4))
    y = 100.0 + 5.0 * X[:, 0] + rng.normal(size=200)
    params = {
        "objective": "regression",
        "boosting": "dart",
        "drop_rate": 1.0,
        "skip_drop": 0.0,
        "num_leaves": 4,
        "learning_rate": 0.1,
        "drop_seed": 3,
        "device_type": "cpu",
        "verbosity": -1,
    }
    dtrain = flc.Dataset(X, y, params=params)
    bst_1 = flc.train(params, dtrain, num_boost_round=1)
    bst_4 = flc.train(params, dtrain, num_boost_round=4)
    # Rolling back to iteration 1 must undo DART normalization while keeping init bias un-scaled
    p1 = bst_1.predict(X)
    bst_4.rollback_one_iter()
    bst_4.rollback_one_iter()
    bst_4.rollback_one_iter()
    np.testing.assert_allclose(bst_4.predict(X), p1, rtol=1e-6, atol=1e-6)


# =============================================================================
# #1567: refit renews leaves for quantile, mape, regression_l1, multi_quantile
# =============================================================================


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
@pytest.mark.parametrize(
    "obj_params",
    [
        {"objective": "quantile", "alpha": 0.9},
        {"objective": "quantile", "alpha": 0.2},
        {"objective": "mape"},
        {"objective": "regression_l1"},
        {"objective": "multi_quantile", "quantile_alpha": [0.1, 0.5, 0.9]},
    ],
)
def test_1567_refit_renews_leaves_on_training_data(device, obj_params):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 5))
    y = 10.0 + X[:, 0] * 3.0 + X[:, 1] * X[:, 2] + rng.normal(size=1500)
    params = {
        **obj_params,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "device_type": device,
        "deterministic": True,
        "verbosity": -1,
    }
    if device == "cuda":
        params["quant_mode"] = "none"
    bst = flc.train(params, flc.Dataset(X, y, params=params), num_boost_round=30)
    refit = bst.refit(X, y, decay_rate=0.0)
    np.testing.assert_allclose(refit.predict(X), bst.predict(X), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
@pytest.mark.parametrize("objective", ["quantile", "mape", "regression_l1"])
def test_1567_refit_empty_leaves_safe(device, objective):
    """Refitting on a small subset where many leaves receive 0 rows must stay finite and not crash."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1000, 4))
    y = 10.0 + 2.0 * X[:, 0] - X[:, 1] + rng.normal(size=1000)
    params = {
        "objective": objective,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "device_type": device,
        "verbosity": -1,
    }
    bst = flc.train(params, flc.Dataset(X, y, params=params), num_boost_round=15)
    # Only 25 rows -> some of the 31 leaves will receive 0 rows
    refit = bst.refit(X[:25], y[:25], decay_rate=0.5)
    preds = refit.predict(X)
    assert np.isfinite(preds).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_1567_refit_rf_quantile_renews_leaves(device):
    rng = np.random.default_rng(2)
    X = rng.normal(size=(800, 4))
    y = 10.0 + 3.0 * X[:, 0] + rng.normal(size=800)
    params = {
        "objective": "quantile",
        "alpha": 0.9,
        "boosting": "rf",
        "feature_fraction": 0.75,
        "num_leaves": 15,
        "device_type": device,
        "verbosity": -1,
    }
    bst = flc.train(params, flc.Dataset(X, y, params=params), num_boost_round=10)

    def loss(p):
        return float(np.mean(np.maximum(0.9 * (y - p), -0.1 * (y - p))))

    before = loss(bst.predict(X))
    after = loss(bst.refit(X, y, decay_rate=0.0).predict(X))
    assert after <= before * 1.05


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_1567_refit_rf_one_leaf_stump_renews_root(device):
    """A 1-leaf RF stump (no splits) must renew its root output on refit just like training."""
    rng = np.random.default_rng(11)
    X = rng.normal(size=(100, 3))
    y = np.arange(10.0, 110.0)
    params = {
        "objective": "regression_l1",
        "boosting": "rf",
        "boost_from_average": False,
        "min_gain_to_split": 1e9,
        "bagging_fraction": 1.0,
        "feature_fraction": 0.8,
        "device_type": device,
        "verbosity": -1,
    }
    bst = flc.train(params, flc.Dataset(X, y, params=params), num_boost_round=3)
    train_pred = bst.predict(X)
    np.testing.assert_allclose(train_pred, 59.5, rtol=1e-5, atol=1e-5)
    refit_pred = bst.refit(X, y, decay_rate=0.0).predict(X)
    np.testing.assert_allclose(refit_pred, train_pred, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_1567_refit_rf_respects_row_mult(device):
    """RF refit leaf renewal must exclude inactive rows (row_mult == 0) on both CPU and CUDA."""
    X = np.array([[0.0, 0.0], [1.0, 1.0]] * 10 + [[0.0, 0.0], [1.0, 1.0]] * 40, dtype=np.float32)
    y = np.array([10.0, 12.0] * 10 + [1000.0, 1000.0] * 40, dtype=np.float32)
    mask = np.array([1] * 20 + [0] * 80, dtype=np.uint8)
    params = {
        "objective": "regression_l1",
        "boosting": "rf",
        "bagging_fraction": 1.0,
        "feature_fraction": 0.5,
        "min_data_in_leaf": 2,
        "num_leaves": 2,
        "device_type": device,
        "verbosity": -1,
    }
    dtrain = flc.Dataset(X, y, params=params)
    bst = flc.Booster(params, dtrain)
    bst.set_row_mult(mask)
    for _ in range(3):
        bst.update()
    before = bst.predict([[0.0, 0.0], [1.0, 1.0]])
    np.testing.assert_allclose(before, [10.0, 12.0], atol=1e-3)
    _refit_inplace(bst, X, decay_rate=0.0)
    after = bst.predict([[0.0, 0.0], [1.0, 1.0]])
    np.testing.assert_allclose(after, [10.0, 12.0], atol=1e-3)


# =============================================================================
# #1568: Binary Dataset files preserve all targets of a 2-D label (and NaNs)
# =============================================================================


@pytest.mark.parametrize("with_nans", [False, True])
def test_1568_save_binary_2d_labels(tmp_path, with_nans):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4))
    Y = np.column_stack([X[:, 0] * 2.0, X[:, 1] - X[:, 2], X[:, 3] + 5.0]).astype(np.float32)
    if with_nans:
        # NaNs in target 0 and in targets 1..2 (including across 32-bit mask word boundaries)
        Y[0, 0] = np.nan
        Y[33, 1] = np.nan
        Y[599, 2] = np.nan
    params = {"objective": "multi_regression", "num_class": 3, "device_type": "cpu", "verbosity": -1}
    bin_path = tmp_path / "multi_target.bin"

    ds_orig = flc.Dataset(X, Y, params=params)
    ds_orig.save_binary(str(bin_path))

    ds_loaded = flc.Dataset(str(bin_path), params=params).construct()
    np.testing.assert_array_equal(ds_loaded.get_label(), ds_orig.get_label())

    m_orig = flc.train(params, ds_orig, num_boost_round=10)
    m_loaded = flc.train(params, ds_loaded, num_boost_round=10)
    np.testing.assert_allclose(m_loaded.predict(X), m_orig.predict(X), rtol=0, atol=0)


def test_1568_save_binary_2d_labels_nans_only_in_extra_target(tmp_path):
    """NaNs only in target >= 1 (target 0 completely finite) must still round-trip cleanly."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(130, 3))
    Y = np.column_stack([X[:, 0], X[:, 1]]).astype(np.float32)
    Y[5, 1] = np.nan
    Y[129, 1] = np.nan
    params = {"objective": "multi_regression", "num_class": 2, "device_type": "cpu", "verbosity": -1}
    bin_path = tmp_path / "extra_nan.bin"

    ds_orig = flc.Dataset(X, Y, params=params)
    ds_orig.save_binary(str(bin_path))
    ds_loaded = flc.Dataset(str(bin_path), params=params).construct()
    np.testing.assert_array_equal(ds_loaded.get_label(), ds_orig.get_label())
    m_orig = flc.train(params, ds_orig, num_boost_round=5)
    m_loaded = flc.train(params, ds_loaded, num_boost_round=5)
    np.testing.assert_allclose(m_loaded.predict(X), m_orig.predict(X), rtol=0, atol=0)


# =============================================================================
# #1569: DiverseEnsemble.fit / predict / transform_features on sparse with NaNs
# =============================================================================


@pytest.mark.parametrize("sparse_cls", [sp.csr_matrix, sp.csc_matrix])
def test_1569_diverse_ensemble_sparse_with_nans(sparse_cls):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 6))
    y = X[:, 0] + X[:, 1] * X[:, 3]
    X_nan = np.where(X > 1.5, np.nan, X)
    X_sp = sparse_cls(X_nan)

    ens = flc.DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold=3,
        num_boost_round=15,
        device_type="cpu",
        missing_summary=True,
    )
    ens.fit(X_sp, y)
    assert ens.na_summary_blocks_ > 0

    X_tf = ens.transform_features(X_sp)
    assert sp.issparse(X_tf)
    assert X_tf.shape == (X.shape[0], X.shape[1] + 1 + ens.na_summary_blocks_)

    preds = ens.predict(X_sp)
    assert preds.shape == (X.shape[0],)
    assert np.isfinite(preds).all()


# =============================================================================
# #1570: sklearn.base.clone / cross_val_score / GridSearchCV on all estimators
# =============================================================================


@pytest.mark.parametrize(
    "estimator",
    [
        IterativeRandomForest(task="binary", n_iter=2, n_estimators=10, device="cpu"),
        MissForestImputer(max_iter=2, n_estimators=10, device="cpu"),
        MultiOutputFalcataClassifier(n_estimators=10, max_depth=3, device="cpu"),
        MultiOutputFalcataRegressor(n_estimators=10, max_depth=3, device="cpu"),
        FalcataClassifierChain(n_estimators=10, max_depth=3, device="cpu"),
        FalcataClassifierChainEnsemble(n_chains=2, n_estimators=10, max_depth=3, device="cpu"),
        VectorLeafMultiLabelClassifier(n_estimators=10, num_leaves=7, device="cpu"),
        flc.EBMClassifier(max_rounds=20, max_interaction_rounds=0, outer_bags=2, device="cpu"),
        flc.EBMRegressor(max_rounds=20, max_interaction_rounds=0, outer_bags=2, device="cpu"),
        flc.CausalForest(n_estimators=10, max_depth=3, device_type="cpu"),
        flc.UpliftForest(n_estimators=10, max_depth=3, device_type="cpu"),
        flc.CatSetForest(n_estimators=10, max_depth=3, device="cpu"),
    ],
)
def test_1570_sklearn_clone_and_set_params(estimator):
    cloned = clone(estimator)
    assert type(cloned) is type(estimator)
    assert cloned is not estimator
    assert cloned.get_params(deep=True) == estimator.get_params(deep=True)
    # Invalid parameter must raise ValueError per sklearn protocol
    with pytest.raises(ValueError, match="Invalid parameter"):
        cloned.set_params(not_a_real_param=123)


def test_1570_clone_after_set_params_with_numpy_scalars():
    """clone(est.set_params(...)) must succeed even when NumPy scalar values are passed."""
    cases = [
        (flc.EBMRegressor(device="cpu"), {"learning_rate": np.float64(0.2), "max_rounds": np.int64(25)}),
        (flc.CausalForest(device_type="cpu"), {"n_estimators": np.int64(12), "honest_fraction": np.float64(0.4)}),
        (MultiOutputFalcataClassifier(device="cpu"), {"n_estimators": np.int64(8), "learning_rate": np.float64(0.05)}),
        (MissForestImputer(device="cpu"), {"n_estimators": np.int64(8), "max_iter": np.int64(3)}),
        (flc.CatSetForest(device="cpu"), {"n_estimators": np.int64(8), "learning_rate": np.float64(0.05)}),
    ]
    for est, upd in cases:
        est.set_params(**upd)
        cloned = clone(est)
        assert cloned.get_params() == est.get_params()


def test_1570_ebm_and_multilabel_cross_val_and_grid_search():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 4)).astype(np.float32)
    y_cls = (X[:, 0] + X[:, 1] > 0).astype(np.int32)
    y_reg = (X[:, 0] * 2.0 + X[:, 1] + rng.normal(scale=0.1, size=80)).astype(np.float32)
    Y_ml = np.column_stack([y_cls, (X[:, 2] > 0).astype(np.int32)])
    Y_mr = np.column_stack([y_reg, X[:, 2] - X[:, 3]]).astype(np.float32)

    cls = flc.EBMClassifier(max_rounds=20, max_interaction_rounds=0, outer_bags=2, interactions=0, device="cpu")
    scores = cross_val_score(cls, X, y_cls, cv=2, error_score="raise")
    assert scores.shape == (2,)
    assert np.isfinite(scores).all()

    gs = GridSearchCV(
        flc.EBMRegressor(max_rounds=15, max_interaction_rounds=0, outer_bags=2, interactions=0, device="cpu"),
        param_grid={"learning_rate": [0.05, 0.1]},
        cv=2,
        error_score="raise",
    )
    gs.fit(X, y_reg)
    assert np.isfinite(gs.best_score_)

    irf_cls = IterativeRandomForest(
        task="binary", n_iter=1, n_estimators=6, max_depth=3, n_bootstrap=2, n_rit_trees=10, device="cpu"
    )
    for sc in (None, "accuracy"):
        s = cross_val_score(irf_cls, X, y_cls, cv=2, scoring=sc, error_score="raise")
        assert np.isfinite(s).all()

    for ml_est in (
        MultiOutputFalcataClassifier(n_estimators=5, max_depth=2, device="cpu"),
        FalcataClassifierChain(n_estimators=5, max_depth=2, device="cpu"),
        FalcataClassifierChainEnsemble(n_chains=2, n_estimators=5, max_depth=2, device="cpu"),
        VectorLeafMultiLabelClassifier(n_estimators=5, num_leaves=4, device="cpu"),
    ):
        for sc in (None, "accuracy"):
            s = cross_val_score(ml_est, X, Y_ml, cv=2, scoring=sc, error_score="raise")
            assert np.isfinite(s).all()

    mr_est = MultiOutputFalcataRegressor(n_estimators=5, max_depth=2, device="cpu")
    for sc in (None, "r2"):
        s = cross_val_score(mr_est, X, Y_mr, cv=2, scoring=sc, error_score="raise")
        assert np.isfinite(s).all()


# =============================================================================
# #1571: Sound child-unsplittable pruning under varying Hessians (correctness)
# =============================================================================


def test_1571_varying_hessian_sound_pruning_preserves_child_splits():
    """A feature unsplittable in parent due to high-Hessian rows must still split in child once they leave."""
    # 300 rows, min_data_in_leaf=50:
    # - 100 rows: f0=0, f1=0, w=1.0, y=-1  (sum_w=100)
    # - 100 rows: f0=0, f1=1, w=1.0, y=+1  (sum_w=100)
    # - 100 rows: f0=1, f1=1, w=5.0, y=+5  (sum_w=500)
    # At root (total_w=700):
    # - f0 splits 200 vs 500 -> estimated counts 86 vs 214 (>= 50): splittable.
    # - f1 splits 100 vs 600 -> estimated counts 43 vs 257 (43 < 50): UNSPLITTABLE at root.
    # In child f0==0 (200 rows, total_w=200):
    # - f1 splits 100 vs 100 -> estimated counts 100 vs 100 (>= 50): MUST split in child.
    f0 = np.array([0.0] * 200 + [1.0] * 100, dtype=np.float32)
    f1 = np.array([0.0] * 100 + [1.0] * 200, dtype=np.float32)
    w = np.array([1.0] * 200 + [5.0] * 100, dtype=np.float32)
    y = np.array([-1.0] * 100 + [1.0] * 100 + [5.0] * 100, dtype=np.float32)

    X = np.column_stack([f0, f1])
    params = {
        "objective": "regression",
        "min_data_in_leaf": 50,
        "min_sum_hessian_in_leaf": 1e-3,
        "num_leaves": 4,
        "learning_rate": 0.1,
        "device_type": "cpu",
        "num_threads": 1,
        "verbosity": -1,
    }
    bst = flc.train(params, flc.Dataset(X, y, weight=w, params=params), num_boost_round=1)
    # Must split on f0 first, then split the f0==0 child on f1 (3 leaves total)
    assert bst.dump_model()["tree_info"][0]["num_leaves"] == 3


def test_1571_wide_sparse_binary_correctness_and_speed():
    """Smoke check on wide sparse binary data with deep trees."""
    rng = np.random.default_rng(42)
    X = sp.random(4000, 400, density=0.02, format="csr", random_state=rng, dtype=np.float32)
    y = (rng.normal(size=4000) + np.asarray(X[:, :5].sum(axis=1)).ravel() > 0).astype(np.float32)
    params = {
        "objective": "binary",
        "num_leaves": 63,
        "min_data_in_leaf": 50,
        "learning_rate": 0.1,
        "num_threads": 4,
        "device_type": "cpu",
        "deterministic": True,
        "verbosity": -1,
    }
    t0 = time.perf_counter()
    bst = flc.train(params, flc.Dataset(X, y, params=params), num_boost_round=4)
    elapsed = time.perf_counter() - t0
    preds = bst.predict(X)
    assert np.isfinite(preds).all()
    assert elapsed < 30.0


def test_1571_extra_trees_histogram_pool_size_invariance():
    """Varying-Hessian pruning must not perturb extra_trees RNG draws across histogram_pool_size values."""
    rng = np.random.default_rng(99)
    X = sp.random(1500, 60, density=0.05, format="csr", random_state=rng, dtype=np.float32).toarray()
    y = rng.normal(size=1500).astype(np.float32)
    w = rng.uniform(0.1, 10.0, size=1500).astype(np.float32)
    base_params = {
        "objective": "regression",
        "extra_trees": True,
        "deterministic": True,
        "num_threads": 1,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "learning_rate": 0.1,
        "device_type": "cpu",
        "verbosity": -1,
    }
    p_unlim = flc.train(
        {**base_params, "histogram_pool_size": -1},
        flc.Dataset(X, y, weight=w, params=base_params),
        num_boost_round=5,
    ).predict(X)
    p_tiny = flc.train(
        {**base_params, "histogram_pool_size": 0.01},
        flc.Dataset(X, y, weight=w, params=base_params),
        num_boost_round=5,
    ).predict(X)
    np.testing.assert_array_equal(p_tiny, p_unlim)
