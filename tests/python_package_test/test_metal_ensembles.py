"""Comprehensive tests for Apple Silicon Metal Ensemble, DiverseEnsemble, predict_many, and Auto routing."""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _C_API_DTYPE_FLOAT32, _C_API_DTYPE_FLOAT64, _LIB, _c_str, _has_metal_predictor
from falcata.diverse_ensemble import DiverseEnsemble, ModelSpec
from falcata.ensemble import _POLICY_FOLD_MASK, Bags, Ensemble, TimeSeriesSplit, _run_ensemble_train_cuda
from falcata.imbalance import BalancedROS, BalancedRUS, Bootstrap, Subsample

pytestmark = pytest.mark.skipif(
    not _has_metal_predictor(),
    reason="Apple Silicon Metal backend is not available in this build/host",
)


def _make_regression(n: int = 800, p: int = 12, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (
        1.5 * X[:, 0]
        - 0.8 * X[:, 1] ** 2
        + 0.7 * np.sin(X[:, 2] * 2.0)
        + 0.5 * X[:, 3] * X[:, 4]
        + rng.normal(scale=0.15, size=n)
    ).astype(np.float32)
    return X, y


def _make_binary(n: int = 900, p: int = 12, seed: int = 1, pos_shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    logit = 1.4 * X[:, 0] - 1.1 * X[:, 1] + 0.9 * X[:, 2] * X[:, 3] + pos_shift
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.uniform(size=n) < prob).astype(np.float32)
    return X, y


def _make_multiclass(n: int = 900, p: int = 12, n_classes: int = 4, seed: int = 2) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    logits = np.column_stack(
        [
            1.2 * X[:, 0] - 0.7 * X[:, 1],
            -1.0 * X[:, 0] + 1.1 * X[:, 2],
            0.9 * X[:, 1] + 0.8 * X[:, 3],
            -0.8 * X[:, 2] - 0.9 * X[:, 3],
        ]
    )[:, :n_classes]
    logits += rng.normal(scale=0.25, size=logits.shape)
    y = np.argmax(logits, axis=1).astype(np.float32)
    return X, y


def test_metal_ensemble_regression_cpu_parity_and_aggregations() -> None:
    """Metal Ensemble training matches CPU closely and fused Metal prediction matches CPU bit-for-bit."""
    X, y = _make_regression(n=600, p=10, seed=10)
    X_tr, y_tr = X[:480], y[:480]
    X_te = np.ascontiguousarray(X[480:], dtype=np.float32)

    base = {
        "objective": "regression",
        "learning_rate": 0.08,
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 10,
        "deterministic": True,
        "num_threads": 4,
        "verbose": -1,
    }
    overrides: dict[str, Any] = {
        "learning_rate": [0.05, 0.08, 0.10, 0.12],
        "num_leaves": [7, 15, 15, 23],
        "feature_fraction": [0.7, 0.8, 0.9, 1.0],
    }

    ens_metal = Ensemble(
        params={**base, "device_type": "metal"},
        members=Bags(k=4, rows=Subsample(0.85), base_seed=42),
        overrides=overrides,
        num_boost_round=25,
    ).fit(X_tr, y_tr)
    ens_metal_repeat = Ensemble(
        params={**base, "device_type": "metal"},
        members=Bags(k=4, rows=Subsample(0.85), base_seed=42),
        overrides=overrides,
        num_boost_round=25,
    ).fit(X_tr, y_tr)
    ens_cpu = Ensemble(
        params={**base, "device_type": "cpu"},
        members=Bags(k=4, rows=Subsample(0.85), base_seed=42),
        overrides=overrides,
        num_boost_round=25,
    ).fit(X_tr, y_tr)

    assert len(ens_metal.boosters_) == 4
    p_m = ens_metal.predict(X_te, device="metal", deterministic=True)
    p_m_repeat = ens_metal_repeat.predict(X_te, device="metal", deterministic=True)
    p_c = ens_cpu.predict(X_te, device="cpu")
    # Repeated Metal training with deterministic=True produces identical models and predictions.
    assert [b.model_to_string() for b in ens_metal.boosters_] == [
        b.model_to_string() for b in ens_metal_repeat.boosters_
    ]
    np.testing.assert_array_equal(p_m, p_m_repeat)
    np.testing.assert_allclose(p_m, p_c, atol=1e-4, rtol=1e-3)

    # Exact bit-parity between fused Metal ensemble agg and CPU agg on the SAME Metal-trained ensemble.
    for agg in ("margin_mean", "prob_mean", "rank_mean"):
        pm_fused = ens_metal.predict(X_te, aggregate=agg, device="metal", deterministic=True)
        pm_cpu = ens_metal.predict(X_te, aggregate=agg, device="cpu")
        np.testing.assert_array_equal(pm_fused, pm_cpu)

    # members=True (N, K) exact bit-parity
    mem_metal = ens_metal.predict(X_te, members=True, device="metal", deterministic=True)
    mem_cpu = ens_metal.predict(X_te, members=True, device="cpu")
    assert mem_metal.shape == (len(X_te), 4)
    np.testing.assert_array_equal(mem_metal, mem_cpu)

    # Custom weights + iteration slice
    w = np.array([0.4, 0.3, 0.2, 0.1])
    pm_w_metal = ens_metal.predict(
        X_te,
        aggregate="margin_mean",
        weights=w,
        start_iteration=2,
        num_iteration=10,
        device="metal",
        deterministic=True,
    )
    pm_w_cpu = ens_metal.predict(
        X_te, aggregate="margin_mean", weights=w, start_iteration=2, num_iteration=10, device="cpu"
    )
    np.testing.assert_array_equal(pm_w_metal, pm_w_cpu)


def test_metal_ensemble_binary_cv_es_oof_imbalance_and_auto() -> None:
    """Metal Ensemble handles binary/focal, CV folds, early stopping, OOF, RUS/ROS/Bootstrap, and device_type='auto'."""
    X, y = _make_binary(n=700, p=10, seed=21, pos_shift=-1.2)
    fids = (np.arange(len(y)) % 4).astype(np.uint8)

    base = {
        "objective": "binary",
        "learning_rate": 0.08,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "deterministic": True,
        "num_threads": 4,
        "verbose": -1,
    }

    # Mean early stopping + OOF + shared_per_iter feature sampling
    ens_mean_m = Ensemble(
        params={**base, "device_type": "metal", "feature_fraction": 0.8},
        members=4,
        feature_sampling="shared_per_iter",
        num_boost_round=30,
    ).fit(X, y, fold_ids=fids, early_stopping_rounds=6, early_stopping_mode="mean", return_oof=True)
    ens_mean_m_repeat = Ensemble(
        params={**base, "device_type": "metal", "feature_fraction": 0.8},
        members=4,
        feature_sampling="shared_per_iter",
        num_boost_round=30,
    ).fit(X, y, fold_ids=fids, early_stopping_rounds=6, early_stopping_mode="mean", return_oof=True)
    ens_mean_c = Ensemble(
        params={**base, "device_type": "cpu", "feature_fraction": 0.8},
        members=4,
        feature_sampling="shared_per_iter",
        num_boost_round=30,
    ).fit(X, y, fold_ids=fids, early_stopping_rounds=6, early_stopping_mode="mean", return_oof=True)

    assert ens_mean_m.oof_predictions_ is not None
    assert ens_mean_m_repeat.oof_predictions_ is not None
    assert ens_mean_c.oof_predictions_ is not None
    assert ens_mean_m.valid_metrics_ is not None
    assert ens_mean_m.oof_predictions_.shape == (len(y),)
    assert np.all(np.isfinite(ens_mean_m.oof_predictions_))
    # Repeated Metal training with deterministic=True produces identical models and OOF predictions.
    assert ens_mean_m.global_best_iteration_ == ens_mean_m_repeat.global_best_iteration_
    assert [b.model_to_string() for b in ens_mean_m.boosters_] == [
        b.model_to_string() for b in ens_mean_m_repeat.boosters_
    ]
    np.testing.assert_array_equal(ens_mean_m.oof_predictions_, ens_mean_m_repeat.oof_predictions_)
    # Cross-device training parity: int32-quantized histograms and float32 GPU split gains vs CPU
    # float64 can flip near-tied cross-feature splits (~4e-6 gain delta on member 2 tree 0) or
    # non-constant-hessian min_data_in_leaf count rounding; assert tight OOF, p99, corr, and logloss parity.
    # Compare the best validation loss, not the iteration: on the CPU, iterations 24 and 28 differ by only 3e-5.
    best_m, best_c = (float(np.min(np.mean(e.valid_metrics_, axis=1))) for e in (ens_mean_m, ens_mean_c))
    assert abs(best_m - best_c) < 0.01
    oof_diff = np.abs(ens_mean_m.oof_predictions_ - ens_mean_c.oof_predictions_)
    assert float(np.mean(oof_diff)) < 0.04
    assert float(np.percentile(oof_diff, 99)) < 0.15
    assert float(np.corrcoef(ens_mean_m.oof_predictions_, ens_mean_c.oof_predictions_)[0, 1]) > 0.98
    eps = 1e-12
    ll_m = -float(
        np.mean(
            y * np.log(np.clip(ens_mean_m.oof_predictions_, eps, 1.0 - eps))
            + (1.0 - y) * np.log(np.clip(1.0 - ens_mean_m.oof_predictions_, eps, 1.0 - eps))
        )
    )
    ll_c = -float(
        np.mean(
            y * np.log(np.clip(ens_mean_c.oof_predictions_, eps, 1.0 - eps))
            + (1.0 - y) * np.log(np.clip(1.0 - ens_mean_c.oof_predictions_, eps, 1.0 - eps))
        )
    )
    assert abs(ll_m - ll_c) < 0.006

    # Exact bit-parity between single-member Metal Ensemble and flc.train(device_type="metal")
    ens_single = Ensemble(
        params={**base, "device_type": "metal"},
        members=1,
        num_boost_round=25,
    ).fit(X, y)
    bst_single = flc.train(
        {**base, "device_type": "metal", "seed": 1},
        flc.Dataset(X, label=y, params={"verbose": -1}),
        num_boost_round=25,
    )
    np.testing.assert_array_equal(
        ens_single.boosters_[0].predict(X, device="cpu"),
        bst_single.predict(X, device="cpu"),
    )

    # Per-fold ES + mixed row policies (Bootstrap, BalancedRUS, BalancedROS, dynamic RUS) + focal override
    member_dicts = [
        {"objective": "binary", "bagging_fraction": 0.8, "bagging_freq": 1},
        {"objective": "focal", "focal_gamma": 2.0},
        {"objective": "binary"},
        {"objective": "binary"},
    ]
    ens_imb = Ensemble(
        params={**base, "device_type": "auto"},
        members=member_dicts,
        num_boost_round=25,
    ).fit(
        X,
        y,
        fold_ids=fids,
        member_fold_ids=[0, 1, 2, 3],
        member_rows=[Bootstrap(), BalancedRUS(ratio=0.5), BalancedROS(ratio=0.5), BalancedRUS(ratio=0.5, dynamic=True)],
        early_stopping_rounds=5,
        early_stopping_mode="per_fold",
        return_oof=True,
        oof_raw_score=True,
    )
    assert ens_imb.oof_predictions_ is not None
    assert np.all(np.isfinite(ens_imb.oof_predictions_))

    # Fused Metal prob_mean + recalibrate_prior exact parity vs CPU
    p_prob_m = ens_imb.predict(
        X[:100], aggregate="prob_mean", recalibrate_prior=True, device="metal", deterministic=True
    )
    p_prob_c = ens_imb.predict(X[:100], aggregate="prob_mean", recalibrate_prior=True, device="cpu")
    np.testing.assert_array_equal(p_prob_m, p_prob_c)


def test_metal_ensemble_multiclass_timeseries_and_timelimit() -> None:
    """Metal Ensemble supports multiclass CV/OOF, TimeSeriesSplit, feature masks, and time_limit."""
    X_mc, y_mc = _make_multiclass(n=600, p=10, n_classes=3, seed=33)
    fids = (np.arange(len(y_mc)) % 3).astype(np.uint8)
    mask = np.ones((3, X_mc.shape[1]), dtype=np.uint8)
    mask[0, -1] = 0
    mask[1, -2] = 0

    ens_mc = Ensemble(
        params={
            "objective": "multiclass",
            "num_class": 3,
            "device_type": "metal",
            "learning_rate": 0.1,
            "num_leaves": 15,
            "min_data_in_leaf": 10,
            "deterministic": True,
            "verbose": -1,
        },
        members=3,
        num_boost_round=20,
    ).fit(
        X_mc,
        y_mc,
        fold_ids=fids,
        member_feature_masks=mask,
        early_stopping_rounds=5,
        early_stopping_mode="per_fold",
        return_oof=True,
    )
    assert ens_mc.oof_predictions_ is not None
    assert ens_mc.oof_predictions_.shape == (len(y_mc), 3)
    np.testing.assert_allclose(ens_mc.oof_predictions_.sum(axis=1), 1.0, atol=1e-6)

    # TimeSeriesSplit + time_limit
    X_ts, y_ts = _make_regression(n=400, p=8, seed=44)
    ts = TimeSeriesSplit(n_splits=3, gap=5)
    tr_s, tr_e, te_s, te_e = ts.fold_ranges(len(y_ts))
    fids_ts = np.full(len(y_ts), 255, dtype=np.uint8)
    for fi in range(3):
        fids_ts[int(te_s[fi]) : int(te_e[fi])] = fi

    ds_ts = flc.Dataset(X_ts, label=y_ts, params={"verbose": -1}).construct()
    res_ts = _run_ensemble_train_cuda(
        train_set=ds_ts,
        base_params={"objective": "regression", "device_type": "metal", "num_leaves": 15, "verbose": -1},
        member_overrides=[{}, {}, {}],
        member_row_policies=[_POLICY_FOLD_MASK] * 3,
        member_fold_ids=[0, 1, 2],
        member_row_params=[1.0] * 3,
        member_row_stochastic=[1] * 3,
        member_seeds=[1, 2, 3],
        member_max_iterations=[-1] * 3,
        fold_ids=fids_ts,
        base_row_mult=None,
        shared_feature_sampling=False,
        num_boost_round=15,
        early_stopping_rounds=0,
        early_stopping_mode=0,
        return_oof=True,
        oof_raw_score=True,
        valid_metric_kind=0,
        use_metal=True,
        member_train_starts=[int(v) for v in tr_s],
        member_train_ends=[int(v) for v in tr_e],
        time_limit=60.0,
    )
    assert len(res_ts["boosters"]) == 3
    oof_ts = res_ts["oof_predictions"]
    assert oof_ts is not None
    assert np.all(np.isnan(oof_ts[fids_ts == 255]))
    assert np.all(np.isfinite(oof_ts[fids_ts != 255]))


def test_metal_diverse_ensemble_binary_regression_multiclass_and_auto() -> None:
    """DiverseEnsemble works cleanly with device_type='metal' and 'auto' across tasks, NaNs, and linear/sparse_oblique."""
    # 1. Binary with device_type="auto" (resolves to "metal" on Apple Silicon) and NaNs
    X_bin, y_bin = _make_binary(n=500, p=10, seed=55)
    X_bin_na = X_bin.copy()
    X_bin_na[::11, 0] = np.nan
    X_bin_na[::13, 2] = np.nan
    de_bin = DiverseEnsemble(
        task="binary",
        preset="fast",
        device_type="auto",
        nfold=3,
        num_boost_round=25,
        early_stopping_rounds=10,
        include_linear_trees=True,
        include_sparse_oblique=True,
        seed=42,
    ).fit(X_bin_na[:400], y_bin[:400])
    assert de_bin.effective_device_type_ == "metal"
    p_bin = de_bin.predict(X_bin_na[400:])
    assert p_bin.shape == (100,)
    assert np.all((p_bin >= 0.0) & (p_bin <= 1.0))

    # 2. Regression with explicit device_type="metal" + to_booster()
    X_reg, y_reg = _make_regression(n=450, p=10, seed=56)
    de_reg = DiverseEnsemble(
        task="regression",
        preset="fast",
        device_type="metal",
        nfold=3,
        num_boost_round=25,
        early_stopping_rounds=10,
        include_linear_trees=False,
        seed=7,
    ).fit(X_reg[:360], y_reg[:360])
    assert de_reg.effective_device_type_ == "metal"
    p_reg = de_reg.predict(X_reg[360:])
    assert p_reg.shape == (90,)
    assert np.all(np.isfinite(p_reg))

    # 3. Multiclass with device_type="metal"
    X_mc, y_mc = _make_multiclass(n=450, p=10, n_classes=3, seed=57)
    de_mc = DiverseEnsemble(
        task="multiclass",
        num_class=3,
        preset="fast",
        device_type="metal",
        nfold=3,
        num_boost_round=20,
        early_stopping_rounds=8,
        seed=9,
    ).fit(X_mc[:360], y_mc[:360])
    assert de_mc.effective_device_type_ == "metal"
    p_mc = de_mc.predict(X_mc[360:])
    assert p_mc.shape == (90, 3)
    np.testing.assert_allclose(p_mc.sum(axis=1), 1.0, atol=1e-5)

    # 4. Explicit custom specs including linear_tree & sparse_oblique routed cleanly under device_type="metal"
    custom_specs = [
        ModelSpec(name="gbdt_metal", params={"num_leaves": 15}),
        ModelSpec(name="lin_cpu", params={"linear_tree": True, "num_leaves": 7}),
        ModelSpec(name="so_cpu", params={"split_axis": "sparse_oblique", "num_leaves": 7}),
    ]
    de_custom = DiverseEnsemble(
        task="regression",
        specs=custom_specs,
        device_type="metal",
        nfold=3,
        num_boost_round=15,
        early_stopping_rounds=5,
        include_oblique=False,
        include_linear_trees=False,
        include_sparse_oblique=False,
        feature_interactions=False,
        seed=11,
    ).fit(X_reg[:300], y_reg[:300])
    p_custom = de_custom.predict(X_reg[300:360])
    assert p_custom.shape == (60,)
    assert np.all(np.isfinite(p_custom))


def test_metal_predict_many_auto_explicit_and_bit_parity() -> None:
    """flc.predict_many works on Metal with device='metal' and device=None (auto) with exact CPU bit-parity."""
    X_reg, y_reg = _make_regression(n=600, p=12, seed=61)
    X_bin, y_bin = _make_binary(n=600, p=12, seed=62)
    X_mc, y_mc = _make_multiclass(n=600, p=12, n_classes=3, seed=63)

    b_reg = flc.train(
        {"objective": "regression", "device_type": "metal", "num_leaves": 15, "verbose": -1},
        flc.Dataset(X_reg, label=y_reg, params={"verbose": -1}),
        num_boost_round=25,
    )
    b_bin = flc.train(
        {"objective": "binary", "device_type": "metal", "num_leaves": 15, "verbose": -1},
        flc.Dataset(X_bin, label=y_bin, params={"verbose": -1}),
        num_boost_round=20,
    )
    b_mc = flc.train(
        {"objective": "multiclass", "num_class": 3, "device_type": "metal", "num_leaves": 15, "verbose": -1},
        flc.Dataset(X_mc, label=y_mc, params={"verbose": -1}),
        num_boost_round=15,
    )

    X_f32 = np.ascontiguousarray(X_reg[:200], dtype=np.float32)
    X_f64 = np.ascontiguousarray(X_reg[:200], dtype=np.float64)
    X_fort = np.asfortranarray(X_reg[:200], dtype=np.float32)

    # Shared input, duplicate booster with different iteration ranges, device=None (auto -> Metal on Mac)
    boosters = [b_reg, b_reg, b_bin, b_mc]
    starts = [0, 5, 0, 0]
    nums = [25, 10, 20, 15]
    for raw_score in (False, True):
        for X_in in (X_f32, X_f64, X_fort):
            res_auto = flc.predict_many(
                boosters, X_in, start_iteration=starts, num_iteration=nums, raw_score=raw_score, deterministic=True
            )
            res_metal = flc.predict_many(
                boosters,
                X_in,
                start_iteration=starts,
                num_iteration=nums,
                raw_score=raw_score,
                deterministic=True,
                device="metal",
            )
            res_fast = flc.predict_many(
                boosters,
                X_in,
                start_iteration=starts,
                num_iteration=nums,
                raw_score=raw_score,
                deterministic=False,
                device="metal",
            )
            assert len(res_auto) == len(boosters)
            for b, s, n_it, pa, pm, pf in zip(boosters, starts, nums, res_auto, res_metal, res_fast, strict=True):
                ref = b.predict(X_in, start_iteration=s, num_iteration=n_it, raw_score=raw_score, device="cpu")
                np.testing.assert_array_equal(pa, ref)
                np.testing.assert_array_equal(pm, ref)
                np.testing.assert_allclose(pf, ref, atol=1e-5, rtol=1e-5)

    # Per-job inputs of different row counts
    res_per_job = flc.predict_many(
        [b_reg, b_bin],
        [X_f32[:50], X_f32[50:175]],
        deterministic=True,
        device="metal",
    )
    np.testing.assert_array_equal(res_per_job[0], b_reg.predict(X_f32[:50], device="cpu"))
    np.testing.assert_array_equal(res_per_job[1], b_bin.predict(X_f32[50:175], device="cpu"))

    # Empty jobs and invalid device
    assert flc.predict_many([], X_f32, device="metal") == []
    with pytest.raises(ValueError, match="device"):
        flc.predict_many([b_reg], X_f32, device="tpu")


def test_metal_predict_for_mat_auto_c_api() -> None:
    """FLC_BoosterPredictForMatAuto supports device_mode=0 (auto -> Metal) and device_mode=3 (explicit Metal)."""
    X, y = _make_regression(n=2000, p=12, seed=71)
    bst = flc.train(
        {"objective": "regression", "device_type": "metal", "num_leaves": 15, "verbose": -1},
        flc.Dataset(X, label=y, params={"verbose": -1}),
        num_boost_round=40,
    )
    # 2000 * 40 = 80,000 >= 50,000 so ChoosePredictDeviceMetal selects Metal on device_mode=0.
    for arr, dtype_code in (
        (np.ascontiguousarray(X, dtype=np.float32), _C_API_DTYPE_FLOAT32),
        (np.ascontiguousarray(X, dtype=np.float64), _C_API_DTYPE_FLOAT64),
    ):
        ref_normal = bst.predict(arr, device="cpu")
        ref_leaf = bst.predict(arr, pred_leaf=True, device="cpu").astype(np.float64)

        for device_mode in (0, 1, 3):
            out = np.empty(len(arr), dtype=np.float64)
            out_len = ctypes.c_int64(0)
            used_cuda = ctypes.c_int(-1)
            diag = (ctypes.c_double * 6)()
            ret = _LIB.FLC_BoosterPredictForMatAuto(
                bst._handle,
                arr.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_int(dtype_code),
                ctypes.c_int64(arr.shape[0]),
                ctypes.c_int32(arr.shape[1]),
                ctypes.c_int(1),
                ctypes.c_int(0),  # C_API_PREDICT_NORMAL
                ctypes.c_int(0),
                ctypes.c_int(-1),
                _c_str(""),
                ctypes.c_int(device_mode),
                ctypes.c_int(1),  # deterministic=1
                None,
                ctypes.byref(used_cuda),
                diag,
                ctypes.byref(out_len),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            assert ret == 0
            assert out_len.value == len(arr)
            assert used_cuda.value == 0
            np.testing.assert_array_equal(out, ref_normal)

        # Leaf index via device_mode=3 (explicit Metal)
        out_leaf = np.empty((len(arr), 40), dtype=np.float64)
        out_len = ctypes.c_int64(0)
        ret = _LIB.FLC_BoosterPredictForMatAuto(
            bst._handle,
            arr.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(dtype_code),
            ctypes.c_int64(arr.shape[0]),
            ctypes.c_int32(arr.shape[1]),
            ctypes.c_int(1),
            ctypes.c_int(2),  # C_API_PREDICT_LEAF_INDEX
            ctypes.c_int(0),
            ctypes.c_int(-1),
            _c_str(""),
            ctypes.c_int(3),
            ctypes.c_int(1),
            None,
            None,
            None,
            ctypes.byref(out_len),
            out_leaf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        assert ret == 0
        assert out_len.value == len(arr) * 40
        np.testing.assert_array_equal(out_leaf, ref_leaf)

    # Invalid device_mode rejected cleanly
    out_len = ctypes.c_int64(0)
    out = np.empty(4, dtype=np.float64)
    ret_bad = _LIB.FLC_BoosterPredictForMatAuto(
        bst._handle,
        X[:4].ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int(_C_API_DTYPE_FLOAT32),
        ctypes.c_int64(4),
        ctypes.c_int32(X.shape[1]),
        ctypes.c_int(1),
        ctypes.c_int(0),
        ctypes.c_int(0),
        ctypes.c_int(-1),
        _c_str(""),
        ctypes.c_int(4),
        ctypes.c_int(1),
        None,
        None,
        None,
        ctypes.byref(out_len),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert ret_bad == -1


def test_metal_ensemble_train_c_api_wrapper_and_edge_cases() -> None:
    """Direct C API test for FLC_EnsembleTrainMetal wrapper and zero-row predict_many."""
    X, y = _make_regression(n=300, p=8, seed=81)
    ds = flc.Dataset(X, label=y, params={"verbose": -1}).construct()
    n_members = 2
    overrides = (ctypes.c_char_p * n_members)(_c_str("learning_rate=0.08"), _c_str("learning_rate=0.12"))
    policies = (ctypes.c_int * n_members)(0, 0)
    fids = (ctypes.c_int * n_members)(-1, -1)
    rparams = (ctypes.c_double * n_members)(1.0, 1.0)
    stoch = (ctypes.c_int * n_members)(1, 1)
    seeds = (ctypes.c_uint32 * n_members)(11, 22)
    max_iters = (ctypes.c_int * n_members)(-1, -1)
    out_handles = (ctypes.c_void_p * n_members)()
    out_best = (ctypes.c_int * n_members)()
    out_global_best = ctypes.c_int(0)
    out_completed = ctypes.c_int(0)
    out_stats_ints = (ctypes.c_int * 7)()
    out_stats_doubles = (ctypes.c_double * 3)()

    ret = _LIB.FLC_EnsembleTrainMetal(
        ds._handle,
        _c_str("objective=regression device_type=metal num_leaves=15 min_data_in_leaf=10 verbose=-1"),
        ctypes.c_int(n_members),
        overrides,
        policies,
        fids,
        rparams,
        stoch,
        seeds,
        max_iters,
        None,  # fold_ids
        None,  # base_row_mult
        ctypes.c_int(10),  # num_iterations
        ctypes.c_int(0),  # early_stopping_rounds
        ctypes.c_int(0),  # early_stopping_mode
        ctypes.c_int(0),  # return_oof
        ctypes.c_int(0),  # oof_raw_score
        ctypes.c_int(0),  # valid_metric_kind
        out_handles,
        out_best,
        ctypes.byref(out_global_best),
        ctypes.byref(out_completed),
        None,  # out_valid_metrics
        None,  # out_oof_preds
        None,  # out_member_train_priors
        out_stats_ints,
        out_stats_doubles,
    )
    assert ret == 0
    assert out_completed.value == 10
    boosters = [flc.Booster._from_handle(ctypes.c_void_p(out_handles[i])) for i in range(n_members)]
    try:
        for b in boosters:
            assert b.num_trees() == 10
        # Zero-row predict_many on Metal should return empty arrays cleanly.
        empty_X = np.empty((0, X.shape[1]), dtype=np.float32)
        empty_preds = flc.predict_many(boosters, empty_X, device="metal", deterministic=True)
        assert len(empty_preds) == n_members
        for arr in empty_preds:
            assert arr.shape == (0,)
    finally:
        for b in boosters:
            del b


def test_metal_ensemble_shared_oof_owner_and_timeout_metrics() -> None:
    """Verify deterministic highest-index OOF ownership and clean mid-round timeout valid_metrics."""
    X, y = _make_regression(n=600, p=10, seed=91)
    fids = (np.arange(len(y)) % 2).astype(np.uint8)
    ds = flc.Dataset(X, label=y, params={"device_type": "metal", "verbose": -1}).construct()

    # 1. Shared (oof_group=0, fold_id=0) across member 0 (max_iters=3) and member 1 (max_iters=15)
    # under lockstep Metal (shared_feature_sampling=True): member 1 finishes AFTER member 0, and
    # reverse case where member 0 finishes AFTER member 1 (max_iters=15 vs 3): highest index (1) MUST win!
    res_oof = _run_ensemble_train_cuda(
        train_set=ds,
        base_params={
            "objective": "regression",
            "device_type": "metal",
            "num_leaves": 15,
            "feature_fraction": 0.8,
            "deterministic": True,
            "verbose": -1,
        },
        member_overrides=[{"learning_rate": 0.05}, {"learning_rate": 0.15}, {}],
        member_row_policies=[_POLICY_FOLD_MASK, _POLICY_FOLD_MASK, _POLICY_FOLD_MASK],
        member_fold_ids=[0, 0, 1],
        member_row_params=[1.0, 1.0, 1.0],
        member_row_stochastic=[1, 1, 1],
        member_seeds=[10, 20, 30],
        member_max_iterations=[15, 3, 15],
        fold_ids=fids,
        base_row_mult=None,
        shared_feature_sampling=True,
        num_boost_round=15,
        early_stopping_rounds=0,
        early_stopping_mode=0,
        return_oof=True,
        oof_raw_score=True,
        valid_metric_kind=0,
        use_metal=True,
    )
    oof = res_oof["oof_predictions"]
    assert oof is not None
    # Fold-0 OOF must match member 1 (highest index sharing group 0 / fold 0), NOT member 0!
    b1_pred = res_oof["boosters"][1].predict(X[fids == 0], raw_score=True, device="cpu")
    np.testing.assert_allclose(oof[fids == 0], b1_pred, atol=1e-6, rtol=1e-6)

    # 2. Mid-round timeout with an already-capped member (member 1 has max_iters=1):
    # final row of valid_metrics must NEVER leave an uninitialized 0.0 for an already-stopped member!
    res_to = _run_ensemble_train_cuda(
        train_set=ds,
        base_params={"objective": "regression", "device_type": "metal", "num_leaves": 31, "verbose": -1},
        member_overrides=[{}, {}, {}, {}],
        member_row_policies=[_POLICY_FOLD_MASK] * 4,
        member_fold_ids=[0, 1, 0, 1],
        member_row_params=[1.0] * 4,
        member_row_stochastic=[1] * 4,
        member_seeds=[1, 2, 3, 4],
        member_max_iterations=[200, 1, 200, 1],
        fold_ids=fids,
        base_row_mult=None,
        shared_feature_sampling=False,
        num_boost_round=200,
        early_stopping_rounds=0,
        early_stopping_mode=0,
        return_oof=False,
        oof_raw_score=True,
        valid_metric_kind=0,
        use_metal=True,
        time_limit=0.05,
    )
    vm = res_to["valid_metrics"]
    assert vm is not None
    if res_to["completed_iterations"] >= 2:
        # Members 1 and 3 stopped after iter 1; their final-row metric must equal their iter-1 metric (> 0.0), not 0.0.
        assert vm[-1, 1] == vm[0, 1]
        assert vm[-1, 3] == vm[0, 3]
        assert vm[-1, 1] > 0.0
        assert vm[-1, 3] > 0.0
