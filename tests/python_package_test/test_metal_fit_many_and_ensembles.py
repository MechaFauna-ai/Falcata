"""Tests for Metal fit_many, concurrent Metal ensemble/CV, GPU ensemble agg, and embedded transforms."""

from __future__ import annotations

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _has_metal_predictor

pytestmark = pytest.mark.skipif(
    not _has_metal_predictor(),
    reason="Apple Silicon Metal backend is not available in this build/host",
)


@pytest.mark.parametrize("learner", ["gbdt", "rf", "extra_trees"])
@pytest.mark.parametrize("task", ["regression", "binary"])
def test_fit_many_metal_core_learners(learner: str, task: str) -> None:
    rng = np.random.default_rng(123)
    n_rows, n_feats, n_models = 320, 14, 12
    X = rng.standard_normal((n_rows, n_feats)).astype(np.float32)
    X[rng.random(X.shape) < 0.05] = np.nan
    W = rng.standard_normal((n_feats, n_models)).astype(np.float32) * 0.25
    Y = (X[:, :n_feats] @ W).astype(np.float32)
    Y = np.nan_to_num(Y, nan=0.0) + rng.standard_normal((n_rows, n_models)).astype(np.float32) * 0.3
    if task == "binary":
        Y = (Y > 0.0).astype(np.float32)
    X_test = rng.standard_normal((40, n_feats)).astype(np.float32)

    bm = flc.FitManyBinnedMatrix(X)
    kw = {
        "learner": learner,
        "tasks": task,
        "n_estimators": 16,
        "max_depth": 4,
        "min_child_samples": 4,
        "subsample": 0.8,
        "bootstrap": learner != "gbdt",
        "max_features": "sqrt" if learner != "gbdt" else 1.0,
        "X_test": X_test,
        "return_oob_predictions": True,
        "return_train_predictions": True,
        "keep_models": True,
    }
    rc = flc.fit_many(bm, Y, device="cpu", **kw)
    rm = flc.fit_many(bm, Y, device="metal", **kw)

    assert rm.peak_gpu_mb > 0.0
    assert rm.importances_gain.shape == (n_models, n_feats)
    assert np.all(np.isfinite(rm.importances_gain))
    assert np.all(np.isfinite(rm.train_predictions))
    assert np.all(np.isfinite(rm.test_predictions))
    assert np.mean(np.abs(rc.train_predictions - rm.train_predictions)) < 1e-2
    assert np.mean(np.abs(rc.test_predictions - rm.test_predictions)) < 1e-2
    pred_kept_m = rm.predict(X_test)
    pred_kept_c = rc.predict(X_test)
    assert np.mean(np.abs(pred_kept_c - pred_kept_m)) < 1e-2


def test_fit_many_metal_slot_invariance_and_features() -> None:
    rng = np.random.default_rng(77)
    n_rows, n_feats, n_models = 240, 12, 10
    X = rng.standard_normal((n_rows, n_feats)).astype(np.float32)
    Y = rng.standard_normal((n_rows, n_models)).astype(np.float32)
    rw = rng.uniform(0.2, 2.0, size=(n_rows, n_models)).astype(np.float32)
    rw[:10, :] = 0.0
    fw = rng.uniform(0.1, 3.0, size=(2 * n_feats,)).astype(np.float64)
    fw[0] = 0.0
    X_test = rng.standard_normal((25, n_feats)).astype(np.float32)

    bm = flc.FitManyBinnedMatrix(X)
    kw = {
        "learner": "gbdt",
        "n_estimators": 15,
        "max_depth": 3,
        "subsample": 0.75,
        "early_stopping_window": 4,
        "include_shadow_features": True,
        "row_weights": rw,
        "feature_weights": fw,
        "X_test": X_test,
        "return_train_predictions": True,
        "return_oob_predictions": True,
        "keep_models": True,
    }
    r_s1 = flc.fit_many(bm, Y, device="metal", max_active_slots=1, **kw)
    r_s4 = flc.fit_many(bm, Y, device="metal", max_active_slots=4, **kw)

    # Active slot pool size must never alter any output bit.
    np.testing.assert_array_equal(r_s1.n_iters, r_s4.n_iters)
    np.testing.assert_array_equal(r_s1.importances_gain_raw, r_s4.importances_gain_raw)
    np.testing.assert_array_equal(r_s1.train_predictions, r_s4.train_predictions)
    np.testing.assert_array_equal(r_s1.test_predictions, r_s4.test_predictions)
    np.testing.assert_array_equal(r_s1.predict(X_test), r_s4.predict(X_test))


def test_fit_many_metal_high_level_consumers() -> None:
    rng = np.random.default_rng(19)
    X = rng.standard_normal((260, 10)).astype(np.float32)
    X_miss = X.copy()
    X_miss[rng.random(X.shape) < 0.1] = np.nan

    imp_cpu = flc.impute.missforest(X_miss, max_iter=2, n_estimators=12, device="cpu", seed=42)
    imp_met = flc.impute.missforest(X_miss, max_iter=2, n_estimators=12, device="metal", seed=42)
    assert np.all(np.isfinite(imp_met.X_imputed))
    assert np.max(np.abs(imp_cpu.X_imputed - imp_met.X_imputed)) < 1e-2

    grn_cpu = flc.grn.grnboost2(X, n_estimators=15, device="cpu", seed=42)
    grn_met = flc.grn.grnboost2(X, n_estimators=15, device="metal", seed=42)
    assert len(grn_met) == len(grn_cpu)

    y_bin = ((X[:, 0] > 0.0) & (X[:, 1] > 0.0)).astype(np.float32)
    irf_met = flc.irf.irf(X, y_bin, n_iter=2, n_estimators=20, n_bootstrap=4, device="metal", seed=42)
    assert len(irf_met.interactions) > 0
    assert irf_met.interactions[0].features == (0, 1)

    y_sel = (3.0 * X[:, 0] - 2.5 * X[:, 1] + rng.standard_normal(X.shape[0]) * 0.4).astype(np.float32)
    b_cpu = flc.select.boruta(X, y_sel, n_estimators=30, max_runs=15, device="cpu", seed=42)
    b_met = flc.select.boruta(X, y_sel, n_estimators=30, max_runs=15, device="metal", seed=42)
    np.testing.assert_array_equal(b_cpu.support_, b_met.support_)
    assert bool(b_met.support_[0])
    assert bool(b_met.support_[1])

    v_cpu = flc.select.vita(X, y_sel, n_estimators=30, device="cpu", seed=42)
    v_met = flc.select.vita(X, y_sel, n_estimators=30, device="metal", seed=42)
    np.testing.assert_allclose(v_met.pvalue, v_cpu.pvalue, rtol=1e-12, atol=1e-12)

    a_cpu = flc.select.altmann(X, y_sel, n_estimators=30, n_permutations=20, device="cpu", seed=42)
    a_met = flc.select.altmann(X, y_sel, n_estimators=30, n_permutations=20, device="metal", seed=42)
    np.testing.assert_allclose(a_met.pvalue, a_cpu.pvalue, rtol=1e-12, atol=1e-12)


def test_fit_many_metal_edge_cases_and_regression() -> None:
    rng = np.random.default_rng(5)
    X = rng.standard_normal((100, 6)).astype(np.float32)
    X[:, 2] = 1.0  # constant column
    Y = rng.standard_normal((100, 4)).astype(np.float32)

    # Zero estimators
    r0 = flc.fit_many(X, Y, n_estimators=0, device="metal", return_train_predictions=True)
    np.testing.assert_array_equal(r0.n_iters, np.zeros(4, dtype=np.int32))
    assert np.all(np.isfinite(r0.train_predictions))

    # Exact subsample count for near-1.0 subsample (0.99999999 * 100 -> 99 rows, not 100)
    rc_sub = flc.fit_many(
        X, Y, n_estimators=8, subsample=0.99999999, early_stopping_window=3, device="cpu", return_train_predictions=True
    )
    rm_sub = flc.fit_many(
        X,
        Y,
        n_estimators=8,
        subsample=0.99999999,
        early_stopping_window=3,
        device="metal",
        return_train_predictions=True,
    )
    np.testing.assert_array_equal(rm_sub.n_iters, rc_sub.n_iters)

    # Empty-OOB rounds with slot reuse (verifies d_oob_ring is zero-initialized on slot load)
    rw_zero_tail = np.zeros((100, 6), dtype=np.float32)
    rw_zero_tail[:10, :] = 1.0
    Y6 = rng.standard_normal((100, 6)).astype(np.float32)
    r_es1 = flc.fit_many(
        X,
        Y6,
        n_estimators=12,
        subsample=0.8,
        early_stopping_window=3,
        row_weights=rw_zero_tail,
        max_active_slots=1,
        device="metal",
        return_train_predictions=True,
    )
    r_es3 = flc.fit_many(
        X,
        Y6,
        n_estimators=12,
        subsample=0.8,
        early_stopping_window=3,
        row_weights=rw_zero_tail,
        max_active_slots=3,
        device="metal",
        return_train_predictions=True,
    )
    np.testing.assert_array_equal(r_es1.n_iters, r_es3.n_iters)
    np.testing.assert_array_equal(r_es1.train_predictions, r_es3.train_predictions)

    # Large target scale (±1e18): scaled fm_leaf_score avoids float32 square overflow
    X_bigy = np.zeros((100, 2), dtype=np.float32)
    X_bigy[:50, 0] = -1.0
    X_bigy[50:, 0] = 1.0
    Y_bigy = np.where(X_bigy[:, :1] < 0, -1e18, 1e18).astype(np.float32)
    r_big_c = flc.fit_many(X_bigy, Y_bigy, n_estimators=5, max_depth=1, device="cpu", return_train_predictions=True)
    r_big_m = flc.fit_many(X_bigy, Y_bigy, n_estimators=5, max_depth=1, device="metal", return_train_predictions=True)
    assert r_big_m.importances_split[0, 0] == r_big_c.importances_split[0, 0]
    np.testing.assert_allclose(r_big_m.train_predictions, r_big_c.train_predictions, rtol=1e-6)

    # CSR feature masks & auto routing
    masks = [[0, 1, 3], [1, 4, 5], [0, 3, 5], [0, 1, 5]]
    rc = flc.fit_many(X, Y, feature_masks=masks, n_estimators=10, device="cpu", return_train_predictions=True)
    rm = flc.fit_many(X, Y, feature_masks=masks, n_estimators=10, device="metal", return_train_predictions=True)
    assert np.mean(np.abs(rc.train_predictions - rm.train_predictions)) < 1e-3
    ra = flc.fit_many(X, Y, n_estimators=10, device="auto", return_train_predictions=True)
    assert np.all(np.isfinite(ra.train_predictions))


@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
def test_metal_batched_cv_and_concurrent_ensemble_parity(objective: str) -> None:
    rng = np.random.default_rng(101)
    n_rows, n_feats = 1200, 16
    X = rng.standard_normal((n_rows, n_feats)).astype(np.float32)
    if objective == "regression":
        y = (1.5 * X[:, 0] - X[:, 1] + rng.standard_normal(n_rows) * 0.3).astype(np.float32)
        params = {
            "objective": "regression",
            "num_leaves": 15,
            "learning_rate": 0.1,
            "device_type": "metal",
            "verbose": -1,
        }
    elif objective == "binary":
        y = ((X[:, 0] - X[:, 1] + rng.standard_normal(n_rows) * 0.4) > 0.0).astype(np.float32)
        params = {
            "objective": "binary",
            "num_leaves": 15,
            "learning_rate": 0.1,
            "device_type": "metal",
            "verbose": -1,
        }
    else:
        y = rng.integers(0, 4, size=n_rows).astype(np.float32)
        params = {
            "objective": "multiclass",
            "num_class": 4,
            "num_leaves": 15,
            "learning_rate": 0.1,
            "device_type": "metal",
            "verbose": -1,
        }

    ds = flc.Dataset(X, label=y, params={"device_type": "metal"}).construct()
    cv_batched = flc.cv(
        params,
        ds,
        num_boost_round=20,
        nfold=4,
        stratified=(objective != "regression"),
        seed=42,
        batched=True,
    )
    cv_legacy = flc.cv(
        params,
        ds,
        num_boost_round=20,
        nfold=4,
        stratified=(objective != "regression"),
        seed=42,
        batched=False,
    )
    for k, v in cv_batched.items():
        if k.endswith("-mean"):
            np.testing.assert_allclose(v, cv_legacy[k], rtol=1e-10, atol=1e-10)

    # Concurrent Ensemble training with shared Metal dataset buffers
    ens = flc.Ensemble(params=params, members=6, num_boost_round=15).fit(ds)
    assert ens.cost_report()["slots_allocated"] >= 2
    if objective != "multiclass":
        X_pred = rng.standard_normal((2000, n_feats)).astype(np.float32)
        for agg in ("margin_mean", "prob_mean", "rank_mean"):
            pm = ens.predict(X_pred, device="metal", aggregate=agg, deterministic=True)
            pc = ens.predict(X_pred, device="cpu", aggregate=agg)
            np.testing.assert_allclose(pm, pc, rtol=1e-10, atol=1e-10)


def test_metal_concurrent_ensemble_fixedpoint_and_overrides_isolation() -> None:
    rng = np.random.default_rng(505)
    n_rows, n_feats = 1000, 10
    X = rng.standard_normal((n_rows, n_feats)).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5 * X[:, 2] + rng.standard_normal(n_rows) * 0.3).astype(np.float32)
    ds = flc.Dataset(X, label=y, params={"device_type": "metal"}).construct()

    # 1. Fixed-point quantization must stay isolated per member (deterministic across repeated runs)
    fp_params = {
        "objective": "regression",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "quant_mode": "fixedpoint",
        "device_type": "metal",
        "verbose": -1,
    }
    ens_fp1 = flc.Ensemble(params=fp_params, members=4, num_boost_round=15).fit(ds)
    ens_fp2 = flc.Ensemble(params=fp_params, members=4, num_boost_round=15).fit(ds)
    np.testing.assert_array_equal(
        ens_fp1.predict(X[:200], device="cpu", aggregate="margin_mean"),
        ens_fp2.predict(X[:200], device="cpu", aggregate="margin_mean"),
    )

    # 2. Per-member monotone_constraints override must not be overwritten by donor metadata
    base_p = {"objective": "regression", "num_leaves": 15, "learning_rate": 0.1, "device_type": "metal", "verbose": -1}
    mc_members = [
        {"monotone_constraints": [1] + [0] * (n_feats - 1), "seed": 11},
        {"monotone_constraints": [-1] + [0] * (n_feats - 1), "seed": 11},
    ]
    ens_mc = flc.Ensemble(params=base_p, members=mc_members, num_boost_round=20).fit(ds)
    # Check monotonicity of member 0 (increasing in X[:,0]) vs member 1 (decreasing in X[:,0])
    X_grid = np.zeros((50, n_feats), dtype=np.float32)
    X_grid[:, 0] = np.linspace(-3.0, 3.0, 50, dtype=np.float32)
    p0 = ens_mc.boosters_[0].predict(X_grid, device="cpu")
    p1 = ens_mc.boosters_[1].predict(X_grid, device="cpu")
    assert np.all(np.diff(p0) >= -1e-12)
    assert np.all(np.diff(p1) <= 1e-12)

    # 3. cv(return_cvbooster=True) preserves attached validation datasets & unsplittable history
    cv_ret = flc.cv(base_p, ds, num_boost_round=8, nfold=3, stratified=False, seed=42, return_cvbooster=True)
    valid_evals = cv_ret["cvbooster"].eval_valid()
    assert len(valid_evals) == 3
    assert all(len(ev) > 0 for ev in valid_evals)

    cv_nosplit = flc.cv(
        {**base_p, "min_data_in_leaf": n_rows},
        ds,
        num_boost_round=4,
        nfold=3,
        stratified=False,
        seed=42,
        batched=True,
    )
    assert len(cv_nosplit["valid l2-mean"]) == 4


def test_metal_gpu_ensemble_agg_and_pipelined_predict_many() -> None:
    rng = np.random.default_rng(303)
    X_tr = rng.standard_normal((3000, 16)).astype(np.float32)
    y_bin = ((X_tr[:, 0] - 0.5 * X_tr[:, 1] + rng.standard_normal(3000) * 0.4) > 0.0).astype(np.float32)
    ds = flc.Dataset(X_tr, label=y_bin, params={"device_type": "metal"}).construct()
    ens = flc.Ensemble(
        params={"objective": "binary", "num_leaves": 15, "learning_rate": 0.1, "device_type": "metal", "verbose": -1},
        members=16,
        num_boost_round=12,
    ).fit(ds)

    # 16384 * 16 = 262,144 elements -> exercises EnsembleAggregatePredictionsMetal (non-deterministic)
    # and exact CPU FP64 aggregation when deterministic=True.
    X_big = rng.standard_normal((16384, 16)).astype(np.float32)
    raw_fast = ens.predict(X_big, device="metal", members=True, raw_score=True, deterministic=False)
    for agg in ("margin_mean", "prob_mean"):
        pm_fast = ens.predict(X_big, device="metal", aggregate=agg, deterministic=False)
        pm_det = ens.predict(X_big, device="metal", aggregate=agg, deterministic=True)
        pc = ens.predict(X_big, device="cpu", aggregate=agg)
        ref_fast = (
            1.0 / (1.0 + np.exp(-raw_fast.mean(axis=1)))
            if agg == "margin_mean"
            else (1.0 / (1.0 + np.exp(-raw_fast))).mean(axis=1)
        )
        # Note: margin_mean merges trees into one booster (slight float32 sum order diff vs members=True),
        # while prob_mean runs EnsembleAggregatePredictionsMetal directly on raw_fast.
        tol = 1e-6 if agg == "margin_mean" else 1e-12
        np.testing.assert_allclose(pm_fast, ref_fast, rtol=tol, atol=tol)
        np.testing.assert_allclose(pm_fast, pc, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(pm_det, pc, rtol=1e-13, atol=1e-13)

    # Regression for power-of-two boundary (margin ~18 -> prob = 1 - 1.52e-8 must NOT round to 1.0)
    y_sep = (X_tr[:, 0] > 0.0).astype(np.float32)
    ds_sep = flc.Dataset(X_tr, label=y_sep, params={"device_type": "metal"}).construct()
    ens_sep = flc.Ensemble(
        params={"objective": "binary", "num_leaves": 7, "learning_rate": 0.8, "device_type": "metal", "verbose": -1},
        members=16,
        num_boost_round=30,
    ).fit(ds_sep)
    raw_hi = ens_sep.predict(X_big, device="metal", members=True, raw_score=True, deterministic=False)
    pm_hi = ens_sep.predict(X_big, device="metal", aggregate="prob_mean", deterministic=False)
    ref_hi = (1.0 / (1.0 + np.exp(-raw_hi))).mean(axis=1)
    np.testing.assert_allclose(pm_hi, ref_hi, rtol=1e-12, atol=1e-12)
    assert np.all(pm_hi[ref_hi < 1.0] < 1.0)

    # Pipelined predict_many across distinct and duplicate boosters
    boosters = [
        flc.train(
            {"objective": "binary", "num_leaves": 15, "device_type": "metal", "seed": 10 + i, "verbose": -1},
            flc.Dataset(X_tr[:800], label=y_bin[:800]),
            num_boost_round=10,
        )
        for i in range(4)
    ]
    jobs = [boosters[0], boosters[1], boosters[0], boosters[2], boosters[3]]
    pm_list = flc.predict_many(jobs, X_big[:4096], device="metal", deterministic=True)
    for b, pm in zip(jobs, pm_list, strict=True):
        pc = b.predict(X_big[:4096], device="cpu")
        np.testing.assert_allclose(pm, pc, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("order", ["C", "F"])
def test_metal_predict_embedded_oblique_and_feature_pools(dtype: np.dtype, order: str) -> None:
    rng = np.random.default_rng(404)
    X_tr = rng.standard_normal((1200, 14)).astype(np.float32)
    X_tr[rng.random(X_tr.shape) < 0.05] = np.nan
    y_tr = (np.nan_to_num(X_tr[:, 0]) * 1.4 - np.nan_to_num(X_tr[:, 1]) + rng.standard_normal(1200) * 0.25).astype(
        np.float32
    )
    X_p = rng.standard_normal((2500, 14)).astype(dtype)
    X_p[rng.random(X_p.shape) < 0.05] = np.nan
    X_p = np.array(X_p, dtype=dtype, order=order)

    # 1. Embedded ObliquePool (RankGauss)
    op = flc.ObliquePool(num_projections=24, seed=7, rank_gauss=True)
    X_ob = op.fit_transform(X_tr)
    bst_ob = flc.train(
        {"objective": "regression", "num_leaves": 15, "learning_rate": 0.1, "device_type": "metal", "verbose": -1},
        flc.Dataset(X_ob, label=y_tr),
        num_boost_round=25,
    )
    bst_ob.set_oblique_pool(op)
    for kw in ({}, {"pred_leaf": True}, {"pred_contrib": True}):
        pc = bst_ob.predict(X_p, device="cpu", **kw)
        pm = bst_ob.predict(X_p, device="metal", deterministic=True, **kw)
        if kw.get("pred_leaf"):
            np.testing.assert_array_equal(pm, pc)
        else:
            np.testing.assert_allclose(pm, pc, rtol=1e-9, atol=1e-9)

    # 2. Embedded FeaturePool
    fp = flc.FeaturePool(max_interactions=10)
    X_fp = fp.fit_transform(X_tr, y_tr)
    bst_fp = flc.train(
        {"objective": "regression", "num_leaves": 15, "learning_rate": 0.1, "device_type": "metal", "verbose": -1},
        flc.Dataset(X_fp, label=y_tr),
        num_boost_round=25,
    )
    bst_fp.set_feature_pool(fp)
    pc = bst_fp.predict(X_p, device="cpu")
    pm = bst_fp.predict(X_p, device="metal", deterministic=True)
    np.testing.assert_allclose(pm, pc, rtol=1e-9, atol=1e-9)


def test_metal_embedded_pool_with_categorical_and_sanitize():
    rng = np.random.default_rng(79)
    n, p = 800, 12
    X = rng.standard_normal((n, p)).astype(np.float32)
    X[:, 0] = rng.integers(0, 6, size=n).astype(np.float32)
    X[rng.random(n) < 0.05, 1] = 1e-40  # subnormal near zero threshold
    y = (X[:, 0] == 2).astype(np.float64) + 0.7 * X[:, 1] - 0.5 * X[:, 2] + rng.normal(0, 0.2, n)
    fp = flc.FeaturePool(max_interactions=8)
    X_fp = fp.fit_transform(X, y)
    ds = flc.Dataset(X_fp, label=y, categorical_feature=[0])
    bst = flc.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "learning_rate": 0.1,
            "verbose": -1,
            "seed": 79,
        },
        ds,
        num_boost_round=25,
    )
    bst.set_feature_pool(fp)
    for dt in (np.float32, np.float64):
        Xt = X.astype(dt)
        pc = bst.predict(Xt, device="cpu")
        pm = bst.predict(Xt, device="metal", deterministic=True)
        np.testing.assert_allclose(pm, pc, rtol=1e-11, atol=1e-11)
        lc = bst.predict(Xt, device="cpu", pred_leaf=True)
        lm = bst.predict(Xt, device="metal", pred_leaf=True)
        np.testing.assert_array_equal(lm, lc)


def test_metal_cv_edge_cases_unsplittable_grouped_bynode_and_binary_clamp() -> None:
    rng = np.random.default_rng(919)
    n = 400
    # 1. Temporarily unsplittable round (1 informative col + 1 constant col, feature_fraction=0.5)
    X_u = np.zeros((n, 2), dtype=np.float32)
    X_u[:, 0] = rng.standard_normal(n).astype(np.float32)
    y_u = (2.0 * X_u[:, 0] + rng.normal(0, 0.1, n)).astype(np.float32)
    ds_u = flc.Dataset(X_u, label=y_u, params={"device_type": "metal"}).construct()
    p_u = {
        "objective": "regression",
        "num_leaves": 7,
        "learning_rate": 0.1,
        "feature_fraction": 0.5,
        "device_type": "metal",
        "verbose": -1,
        "seed": 7,
    }
    cv_leg = flc.cv(p_u, ds_u, num_boost_round=12, nfold=3, stratified=False, seed=7, batched=False)
    cv_bat = flc.cv(p_u, ds_u, num_boost_round=12, nfold=3, stratified=False, seed=7, batched=True)
    assert len(cv_bat["valid l2-mean"]) == 12
    np.testing.assert_allclose(cv_bat["valid l2-mean"], cv_leg["valid l2-mean"], rtol=1e-10, atol=1e-10)

    # 2. Grouped non-ranking dataset falls back cleanly under batched="auto"
    ds_grp = flc.Dataset(X_u, label=y_u, group=[20] * (n // 20), params={"device_type": "metal"}).construct()
    cv_grp = flc.cv(
        {"objective": "regression", "num_leaves": 7, "learning_rate": 0.1, "device_type": "metal", "verbose": -1},
        ds_grp,
        num_boost_round=5,
        nfold=3,
        stratified=False,
        seed=7,
        batched="auto",
    )
    assert len(cv_grp["valid l2-mean"]) == 5

    # 3. feature_fraction < 1.0 AND feature_fraction_bynode < 1.0 parity vs legacy Metal CV
    X_bn = rng.standard_normal((n, 16)).astype(np.float32)
    y_bn = (X_bn[:, 0] - X_bn[:, 1] + 0.5 * X_bn[:, 2] + rng.normal(0, 0.2, n)).astype(np.float32)
    ds_bn = flc.Dataset(X_bn, label=y_bn, params={"device_type": "metal"}).construct()
    p_bn = {
        "objective": "regression",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "feature_fraction": 0.6,
        "feature_fraction_bynode": 0.6,
        "device_type": "metal",
        "verbose": -1,
        "seed": 19,
    }
    cv_bn_leg = flc.cv(p_bn, ds_bn, num_boost_round=10, nfold=3, stratified=False, seed=19, batched=False)
    cv_bn_bat = flc.cv(p_bn, ds_bn, num_boost_round=10, nfold=3, stratified=False, seed=19, batched=True)
    np.testing.assert_allclose(cv_bn_bat["valid l2-mean"], cv_bn_leg["valid l2-mean"], rtol=1e-10, atol=1e-10)

    # 4. Binary logloss clamping matches legacy BinaryLoglossMetric at extreme confident margins
    X_bin = rng.standard_normal((n, 6)).astype(np.float32)
    y_bin = (X_bin[:, 0] > 0.0).astype(np.float32)
    y_bin[:5] = 1.0 - y_bin[:5]  # flipped outliers to produce large confident wrong margins
    ds_bin = flc.Dataset(X_bin, label=y_bin, params={"device_type": "metal"}).construct()
    p_bin = {
        "objective": "binary",
        "metric": "binary_logloss",
        "num_leaves": 7,
        "learning_rate": 1.0,
        "device_type": "metal",
        "verbose": -1,
        "seed": 23,
    }
    cv_b_leg = flc.cv(p_bin, ds_bin, num_boost_round=35, nfold=3, stratified=True, seed=23, batched=False)
    cv_b_bat = flc.cv(p_bin, ds_bin, num_boost_round=35, nfold=3, stratified=True, seed=23, batched=True)
    np.testing.assert_allclose(cv_b_bat["valid binary_logloss-mean"], cv_b_leg["valid binary_logloss-mean"], rtol=1e-10)


def test_metal_fit_many_score_scale_and_tiny_feature_weights() -> None:
    rng = np.random.default_rng(613)
    # 1,000 rows with +-1e18 targets -> unscaled child score ~4.99e38 (> float32 max)
    X = rng.standard_normal((1000, 8)).astype(np.float32)
    X[:500, 0] = -1.0
    X[500:, 0] = 1.0
    Y = np.where(X[:, :1] < 0.0, -1e18, 1e18).astype(np.float32)
    r_c = flc.fit_many(X, Y, n_estimators=5, max_depth=1, device="cpu", return_train_predictions=True)
    r_m = flc.fit_many(X, Y, n_estimators=5, max_depth=1, device="metal", return_train_predictions=True)
    assert r_m.importances_split[0, 0] == r_c.importances_split[0, 0]
    np.testing.assert_allclose(r_m.train_predictions, r_c.train_predictions, rtol=1e-6)

    # Feature weights outside float32 exponent range (1e-60) must still select feature 0 identically to CPU
    y_norm = np.where(X[:, :1] < 0.0, -2.0, 2.0).astype(np.float32)
    fw = np.array([1e-60] + [0.0] * 7, dtype=np.float64)
    r_fw_c = flc.fit_many(X, y_norm, n_estimators=5, max_depth=1, feature_weights=fw, device="cpu")
    r_fw_m = flc.fit_many(X, y_norm, n_estimators=5, max_depth=1, feature_weights=fw, device="metal")
    assert r_fw_m.importances_split[0, 0] > 0
    np.testing.assert_allclose(r_fw_m.importances_gain, r_fw_c.importances_gain, rtol=1e-6, atol=1e-6)
