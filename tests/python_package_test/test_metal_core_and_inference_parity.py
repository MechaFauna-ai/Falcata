# coding: utf-8
"""Metal parity and fuzz tests for core training/CV and inference features.

Covers:
  1. oob_early_stopping_window on Metal (regression, binary, multi_regression, multi_label)
  2. monotone_constraints_method (intermediate/advanced), monotone_penalty, cegb_penalty_feature_lazy
  3. Batched Metal CV & Ensemble with ranking/query datasets (lambdarank, rank_xendcg)
  4. DiverseEnsemble Tomek Links & vector_leaf routing on Metal
  5. CausalForest Metal nuisance OOF prediction
  6. Native Metal FLC_BuildRowMult (device="metal", bit-exact vs CPU across all policies & fuzz seeds)
  7. Booster.refit_many on Metal (row-major, col-major, weighted, multi-target)
  8. predict_virtual_ensemble, predict_pgbm, predict_pgbm_interval, calibrate_pgbm on Metal
"""

from __future__ import annotations

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _has_metal_predictor
from falcata.imbalance import BalancedROS, BalancedRUS, Bootstrap, FoldMask, Subsample, build_row_mult

pytestmark = pytest.mark.skipif(
    not _has_metal_predictor(),
    reason="Apple Silicon Metal backend is not available in this build/host",
)


def test_metal_oob_early_stopping_window_parity() -> None:
    """oob_early_stopping_window stops accurately per target on Metal."""
    rng = np.random.default_rng(123)
    X = rng.standard_normal((800, 8)).astype(np.float32)
    base = {
        "bagging_freq": 1,
        "bagging_fraction": 0.7,
        "bagging_seed": 11,
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "learning_rate": 0.25,
        "oob_early_stopping_window": 4,
        "deterministic": True,
        "verbosity": -1,
    }
    y_reg = (2.0 * X[:, 0] + rng.normal(size=800)).astype(np.float32)
    y_bin = (X[:, 0] + 0.5 * rng.normal(size=800) > 0).astype(np.float32)
    y_mr = np.column_stack(
        [
            2.0 * X[:, 0] + 0.1 * rng.normal(size=800),
            rng.normal(size=800),
            X[:, 1] + rng.normal(size=800),
        ]
    ).astype(np.float32)
    y_ml = np.column_stack(
        [
            (X[:, 0] > 0).astype(np.float32),
            rng.integers(0, 2, size=800).astype(np.float32),
            (X[:, 1] + rng.normal(size=800) > 0).astype(np.float32),
        ]
    )

    for obj, y, extra in (
        ("regression", y_reg, {}),
        ("binary", y_bin, {}),
        ("multi_regression", y_mr, {"num_class": 3}),
        ("multi_label", y_ml, {"num_class": 3}),
    ):
        bc = flc.train({**base, "objective": obj, "device_type": "cpu", **extra}, flc.Dataset(X, label=y), 60)
        bm = flc.train({**base, "objective": obj, "device_type": "metal", **extra}, flc.Dataset(X, label=y), 60)
        assert bm.current_iteration() < 60
        stops_m = bm.oob_stop_iterations()
        stops_c = bc.oob_stop_iterations()
        assert len(stops_m) == len(stops_c)
        assert all(int(s) > 0 for s in stops_m)
        assert np.all(np.abs(np.asarray(stops_m) - np.asarray(stops_c)) <= 1)


@pytest.mark.parametrize("method", ["intermediate", "advanced"])
def test_metal_monotone_methods_penalty_and_cegb_lazy(method: str) -> None:
    """Monotone intermediate/advanced + monotone_penalty + cegb_penalty_feature_lazy/coupled match CPU."""
    rng = np.random.default_rng(77)
    X = rng.standard_normal((1000, 10)).astype(np.float32)
    y = (1.5 * X[:, 0] - 0.9 * X[:, 1] + 0.4 * X[:, 2] ** 2 + rng.normal(0, 0.25, 1000)).astype(np.float32)
    mc = [1, -1] + [0] * 8

    base = {
        "objective": "regression",
        "num_leaves": 15,
        "monotone_constraints": mc,
        "monotone_constraints_method": method,
        "monotone_penalty": 1.5,
        "cegb_penalty_feature_lazy": [0.05 * (i + 1) for i in range(10)],
        "cegb_penalty_feature_coupled": [0.1] * 10,
        "cegb_penalty_split": 0.02,
        "deterministic": True,
        "verbose": -1,
        "seed": 7,
    }
    bc = flc.train({**base, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=8)
    bm = flc.train({**base, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=8)
    pc = bc.predict(X, device="cpu")
    pm = bm.predict(X, device="metal")
    rmse_c = float(np.sqrt(np.mean((pc - y) ** 2)))
    rmse_m = float(np.sqrt(np.mean((pm - y) ** 2)))
    assert abs(rmse_m - rmse_c) < 0.02

    # Verify strict monotonicity on features 0 (+1) and 1 (-1)
    grid = np.linspace(-2.5, 2.5, 25, dtype=np.float32)
    anchors = X[:16].copy()
    for col, sign in ((0, 1), (1, -1)):
        batch = np.repeat(anchors, len(grid), axis=0)
        batch[:, col] = np.tile(grid, len(anchors))
        preds = bm.predict(batch, device="metal").reshape(len(anchors), len(grid))
        diffs = np.diff(preds, axis=1)
        if sign > 0:
            assert float(np.min(diffs)) >= -1e-5
        else:
            assert float(np.max(diffs)) <= 1e-5

    # Large coupled CEGB penalty + monotone constraints + feature_fraction_bynode (regression test)
    big_coupled = {
        **base,
        "cegb_penalty_feature_coupled": [150.0, 150.0] + [0.0] * 8,
        "cegb_penalty_feature_lazy": [],
        "feature_fraction_bynode": 0.7,
    }
    bm_big = flc.train({**big_coupled, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=10)
    for col, sign in ((0, 1), (1, -1)):
        batch = np.repeat(anchors, len(grid), axis=0)
        batch[:, col] = np.tile(grid, len(anchors))
        preds = bm_big.predict(batch, device="metal").reshape(len(anchors), len(grid))
        diffs = np.diff(preds, axis=1)
        if sign > 0:
            assert float(np.min(diffs)) >= -1e-5
        else:
            assert float(np.max(diffs)) <= 1e-5


@pytest.mark.parametrize("objective", ["lambdarank", "rank_xendcg"])
def test_metal_batched_ranking_cv_parity(objective: str) -> None:
    """Batched Metal CV supports ranking objectives with exact NDCG parity vs legacy Metal CV."""
    rng = np.random.default_rng(42)
    n_queries, q_size = 40, 25
    n = n_queries * q_size
    X = rng.standard_normal((n, 10)).astype(np.float32)
    groups = np.full(n_queries, q_size, dtype=np.int32)
    signal = 2.0 * X[:, 0] - 1.2 * X[:, 1] + 0.5 * X[:, 2] + rng.normal(0, 0.5, n)
    y_rank = np.clip(np.digitize(signal, [-1.5, -0.5, 0.5, 1.5]), 0, 4).astype(np.float32)
    folds = [
        (np.setdiff1d(np.arange(n), np.arange(f * 250, (f + 1) * 250)), np.arange(f * 250, (f + 1) * 250))
        for f in range(4)
    ]

    params = {
        "objective": objective,
        "metric": "ndcg",
        "eval_at": [5],
        "num_leaves": 15,
        "learning_rate": 0.1,
        "deterministic": True,
        "verbose": -1,
        "seed": 7,
    }
    cv_legacy = flc.cv(
        {**params, "device_type": "metal"},
        flc.Dataset(X, label=y_rank, group=groups),
        num_boost_round=10,
        folds=folds,
        batched=False,
    )
    cv_batched = flc.cv(
        {**params, "device_type": "metal"},
        flc.Dataset(X, label=y_rank, group=groups),
        num_boost_round=10,
        folds=folds,
        batched=True,
    )
    cv_cpu = flc.cv(
        {**params, "device_type": "cpu"},
        flc.Dataset(X, label=y_rank, group=groups),
        num_boost_round=10,
        folds=folds,
    )
    np.testing.assert_allclose(cv_batched["valid ndcg@5-mean"], cv_legacy["valid ndcg@5-mean"], atol=1e-12)
    assert abs(cv_batched["valid ndcg@5-mean"][-1] - cv_cpu["valid ndcg@5-mean"][-1]) < 0.03


def test_metal_build_row_mult_bit_exact_fuzz() -> None:
    """Native Metal FLC_BuildRowMult is bit-exact against CPU across all policies and fuzz configs."""
    for seed_idx, (n, seed, stream_id) in enumerate(
        [(1, 0, 0), (17, 3, 1), (257, 19, 2), (4096, 101, 5), (20003, 99991, 13)]
    ):
        rng = np.random.default_rng(1000 + seed_idx)
        labels = (rng.uniform(size=n) < 0.18).astype(np.float32)
        if n >= 2 and (labels.sum() == 0 or labels.sum() == n):
            labels[0] = 0.0
            labels[-1] = 1.0
        fold_ids = rng.integers(0, 5, size=n, dtype=np.uint8)

        cases = [
            (None, None),
            (Subsample(0.35), None),
            (Subsample(0.85), None),
            (Bootstrap(), None),
            (FoldMask(fold_ids, holdout_fold=int(seed_idx % 5)), None),
        ]
        if n >= 2:
            cases.extend(
                [
                    (BalancedRUS(1.0), labels),
                    (BalancedRUS("auto"), labels),
                    (BalancedRUS(0.4), labels),
                    (BalancedROS(1.0, stochastic=False), labels),
                    (BalancedROS(1.0, stochastic=True), labels),
                    (BalancedROS("auto", stochastic=True), labels),
                ]
            )
        for policy, y_arg in cases:
            rc = build_row_mult(y=y_arg, num_data=n, rows=policy, seed=seed, stream_id=stream_id, device="cpu")
            rm = build_row_mult(y=y_arg, num_data=n, rows=policy, seed=seed, stream_id=stream_id, device="metal")
            np.testing.assert_array_equal(rm, rc)

    # Normal-approximation stochastic ROS branch (lambda > 21, ~1% minority class)
    rng_rare = np.random.default_rng(777)
    y_rare = (rng_rare.uniform(size=5000) < 0.01).astype(np.float32)
    rc_rare = build_row_mult(
        y=y_rare, num_data=5000, rows=BalancedROS(1.0, stochastic=True), seed=23, stream_id=1, device="cpu"
    )
    rm_rare = build_row_mult(
        y=y_rare, num_data=5000, rows=BalancedROS(1.0, stochastic=True), seed=23, stream_id=1, device="metal"
    )
    assert np.array_equal(rm_rare[y_rare == 0], rc_rare[y_rare == 0])
    assert int(np.max(np.abs(rm_rare.astype(np.int32) - rc_rare.astype(np.int32)))) <= 1


def test_metal_refit_many_parity() -> None:
    """Booster.refit_many on Metal matches CPU across row-major, col-major, weighted, and multi-target calls."""
    rng = np.random.default_rng(2026)
    X_tr = rng.standard_normal((700, 12)).astype(np.float32)
    y_tr = (1.5 * X_tr[:, 0] - 0.8 * X_tr[:, 1] + 0.3 * rng.standard_normal(700)).astype(np.float32)
    b = flc.train(
        {"objective": "regression", "device_type": "metal", "num_leaves": 15, "verbose": -1, "seed": 7},
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=18,
    )

    X_new_c = np.ascontiguousarray(rng.standard_normal((500, 12)), dtype=np.float32)
    X_new_f = np.asfortranarray(X_new_c.astype(np.float64))
    X_eval = rng.standard_normal((200, 12)).astype(np.float32)
    targets = [
        (1.2 * X_new_c[:, 0] + 0.2 * rng.standard_normal(500)).astype(np.float32),
        (-0.7 * X_new_c[:, 1] + 0.5 * X_new_c[:, 2]).astype(np.float32),
        (X_new_c[:, 0] * X_new_c[:, 1]).astype(np.float32),
    ]
    w = rng.uniform(0.5, 2.0, size=500).astype(np.float32)

    for X_in, sample_w in ((X_new_c, None), (X_new_f, w)):
        ref_cpu = b.refit_many(X_in, targets, weight=sample_w, dataset_params={"device_type": "cpu"})
        ref_metal = b.refit_many(X_in, targets, weight=sample_w, dataset_params={"device_type": "metal"})
        assert len(ref_cpu) == len(ref_metal) == len(targets)
        for bc, bm in zip(ref_cpu, ref_metal, strict=True):
            np.testing.assert_allclose(bm.predict(X_eval, device="cpu"), bc.predict(X_eval, device="cpu"), atol=1e-10)


def test_metal_predict_virtual_ensemble_and_pgbm_parity() -> None:
    """predict_virtual_ensemble, predict_pgbm, predict_pgbm_interval, and calibrate_pgbm match CPU on Metal."""
    rng = np.random.default_rng(3030)
    X = rng.standard_normal((1000, 10)).astype(np.float32)
    y_reg = (1.5 * X[:, 0] - 0.9 * X[:, 1] + 0.3 * X[:, 2] ** 2 + rng.normal(0, 0.3, 1000)).astype(np.float32)
    y_bin = (1.2 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(0, 0.4, 1000) > 0).astype(np.float32)
    y_mc = np.argmax(
        np.column_stack([X[:, 0], -X[:, 0] + X[:, 1], -X[:, 1] + X[:, 2]]),
        axis=1,
    ).astype(np.float32)

    # 1. Virtual ensembles across regression, binary, multiclass, row/col-major, float32/float64, raw_score
    for obj, y, extra in (
        ("regression", y_reg, {}),
        ("binary", y_bin, {}),
        ("multiclass", y_mc, {"num_class": 3}),
    ):
        b = flc.train(
            {"objective": obj, "device_type": "metal", "num_leaves": 15, "verbose": -1, "seed": 7, **extra},
            flc.Dataset(X[:700], label=y[:700]),
            num_boost_round=20,
        )
        for X_test in (
            np.ascontiguousarray(X[700:], dtype=np.float32),
            np.asfortranarray(X[700:], dtype=np.float64),
        ):
            for ptype in ("members", "total_uncertainty"):
                for raw in (False, True):
                    vc = b.predict_virtual_ensemble(
                        X_test, virtual_ensembles_count=5, predict_type=ptype, raw_score=raw, device="cpu"
                    )
                    vm = b.predict_virtual_ensemble(
                        X_test, virtual_ensembles_count=5, predict_type=ptype, raw_score=raw, device="metal"
                    )
                    va = b.predict_virtual_ensemble(
                        X_test, virtual_ensembles_count=5, predict_type=ptype, raw_score=raw, device=None
                    )
                    np.testing.assert_allclose(vm, vc, atol=1e-6, rtol=1e-5)
                    np.testing.assert_allclose(va, vc, atol=1e-6, rtol=1e-5)

        # Regression: pred_early_stop=True must not truncate Metal virtual ensemble segments.
        # Use a batch > 4096 row-tree evaluations per segment so Metal GPU kernels actually execute.
        if obj in ("binary", "multiclass"):
            X_es = np.ascontiguousarray(rng.standard_normal((2000, 10)), dtype=np.float32)
            vc_es = b.predict_virtual_ensemble(
                X_es,
                virtual_ensembles_count=5,
                predict_type="total_uncertainty",
                device="cpu",
                pred_early_stop=True,
                pred_early_stop_freq=1,
                pred_early_stop_margin=0.01,
            )
            vm_es = b.predict_virtual_ensemble(
                X_es,
                virtual_ensembles_count=5,
                predict_type="total_uncertainty",
                device="metal",
                pred_early_stop=True,
                pred_early_stop_freq=1,
                pred_early_stop_margin=0.01,
            )
            np.testing.assert_allclose(vm_es, vc_es, atol=1e-6, rtol=1e-5)

        # Large batch crossing Metal GPU segment dispatch threshold (> 4096 row-tree ops per segment)
        X_big = np.ascontiguousarray(rng.standard_normal((2000, 10)), dtype=np.float32)
        for ptype in ("members", "total_uncertainty"):
            vc_big = b.predict_virtual_ensemble(X_big, virtual_ensembles_count=4, predict_type=ptype, device="cpu")
            vm_big = b.predict_virtual_ensemble(X_big, virtual_ensembles_count=4, predict_type=ptype, device="metal")
            np.testing.assert_allclose(vm_big, vc_big, atol=1e-6, rtol=1e-5)

    # 2. PGBM prediction, interval, and calibration (row-major & col-major, float32 & float64, auto routing)
    b_pg = flc.train(
        {
            "objective": "regression",
            "device_type": "metal",
            "num_leaves": 15,
            "pgbm_leaf_variance": True,
            "verbose": -1,
            "seed": 7,
        },
        flc.Dataset(X[:700], label=y_reg[:700]),
        num_boost_round=20,
    )
    for X_test in (
        np.ascontiguousarray(X[700:], dtype=np.float32),
        np.asfortranarray(X[700:], dtype=np.float64),
    ):
        mc, vc = b_pg.predict_pgbm(X_test, device="cpu")
        mm, vm = b_pg.predict_pgbm(X_test, device="metal")
        ma, va = b_pg.predict_pgbm(X_test, device=None)
        np.testing.assert_allclose(mm, mc, atol=1e-10)
        np.testing.assert_allclose(vm, vc, atol=1e-10)
        np.testing.assert_allclose(ma, mc, atol=1e-10)
        np.testing.assert_allclose(va, vc, atol=1e-10)

        ic = b_pg.predict_pgbm_interval(X_test, alpha=0.1, device="cpu")
        im = b_pg.predict_pgbm_interval(X_test, alpha=0.1, device="metal")
        for a_arr, b_arr in zip(ic, im, strict=True):
            np.testing.assert_allclose(b_arr, a_arr, atol=1e-10)

        cal_c = b_pg.calibrate_pgbm(X_test, y_reg[700:], device="cpu")
        cal_m = b_pg.calibrate_pgbm(X_test, y_reg[700:], device="metal")
        np.testing.assert_allclose(cal_m, cal_c, atol=1e-10)


def test_metal_causal_forest_and_diverse_tomek_routing() -> None:
    """CausalForest nuisance OOF prediction and DiverseEnsemble Tomek cleaning run on Metal."""
    rng = np.random.default_rng(4040)
    X = rng.standard_normal((700, 10)).astype(np.float32)
    T = (X[:, 0] > 0).astype(np.float64)
    Y = (2.0 * T * X[:, 1] + X[:, 2] + rng.normal(0, 0.25, 700)).astype(np.float64)

    cf_c = flc.CausalForest(n_estimators=24, device_type="cpu", seed=7).fit(X[:550], Y[:550], T[:550])
    cf_m = flc.CausalForest(n_estimators=24, device_type="metal", seed=7).fit(X[:550], Y[:550], T[:550])
    tau_c = cf_c.predict(X[550:])
    tau_m = cf_m.predict(X[550:])
    assert np.all(np.isfinite(tau_m))
    assert float(np.corrcoef(tau_c, tau_m)[0, 1]) > 0.95

    # Imbalanced binary DiverseEnsemble with Tomek cleaning on Metal
    y_imb = ((1.4 * X[:, 0] - 1.0 * X[:, 1] - 1.6 + rng.normal(0, 0.4, 700)) > 0).astype(np.float32)
    de = flc.DiverseEnsemble(
        task="binary",
        specs=[flc.ModelSpec(name="gbdt_m", params={"num_leaves": 15}, tomek=True)],
        device_type="metal",
        nfold=3,
        num_boost_round=15,
        early_stopping_rounds=5,
        include_oblique=False,
        include_linear_trees=False,
        include_sparse_oblique=False,
        feature_interactions=False,
        seed=7,
    ).fit(X[:550], y_imb[:550])
    probs = de.predict(X[550:])
    assert probs.shape == (150,)
    assert np.all(np.isfinite(probs))
    assert float(probs.min()) >= 0.0
    assert float(probs.max()) <= 1.0


def test_metal_forced_splits_monotone_and_local_imputation_penalty(tmp_path) -> None:
    """Forced splits enforce monotone constraints and local_imputation applies monotone_penalty before argmax."""
    import json  # noqa: PLC0415

    rng = np.random.default_rng(5150)
    X = rng.standard_normal((800, 6)).astype(np.float32)
    # Decreasing target on col 0, while forcing a +1 monotone constraint on col 0
    y_dec = (-2.0 * X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.2, 800)).astype(np.float32)
    fs_path = tmp_path / "forced_mono.json"
    fs_path.write_text(json.dumps({"feature": 0, "threshold": 0.0}), encoding="utf-8")

    b_fs = flc.train(
        {
            "objective": "regression",
            "device_type": "metal",
            "num_leaves": 7,
            "monotone_constraints": [1, 0, 0, 0, 0, 0],
            "monotone_constraints_method": "advanced",
            "forcedsplits_filename": str(fs_path),
            "verbose": -1,
            "seed": 7,
        },
        flc.Dataset(X, label=y_dec),
        num_boost_round=5,
    )
    grid = np.linspace(-2.5, 2.5, 25, dtype=np.float32)
    anchors = X[:16].copy()
    batch = np.repeat(anchors, len(grid), axis=0)
    batch[:, 0] = np.tile(grid, len(anchors))
    preds = b_fs.predict(batch, device="metal").reshape(len(anchors), len(grid))
    assert float(np.min(np.diff(preds, axis=1))) >= -1e-5

    # Local imputation + positive monotone_penalty must match CPU root split selection
    X_nan = X.copy()
    X_nan[::10, 0] = np.nan
    X_nan[1::10, 1] = np.nan
    y_li = (2.0 * np.nan_to_num(X_nan[:, 0]) + 1.5 * np.nan_to_num(X_nan[:, 1]) + rng.normal(0, 0.2, 800)).astype(
        np.float32
    )
    li_params = {
        "objective": "regression",
        "num_leaves": 7,
        "monotone_constraints": [1, 0, 0, 0, 0, 0],
        "monotone_constraints_method": "basic",
        "monotone_penalty": 5.0,
        "missing_value_policy": "local_imputation",
        "deterministic": True,
        "verbose": -1,
        "seed": 7,
    }
    bc_li = flc.train({**li_params, "device_type": "cpu"}, flc.Dataset(X_nan, label=y_li), num_boost_round=1)
    bm_li = flc.train({**li_params, "device_type": "metal"}, flc.Dataset(X_nan, label=y_li), num_boost_round=1)
    root_c = bc_li.dump_model()["tree_info"][0]["tree_structure"]["split_feature"]
    root_m = bm_li.dump_model()["tree_info"][0]["tree_structure"]["split_feature"]
    assert root_m == root_c
