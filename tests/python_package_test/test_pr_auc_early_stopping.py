# coding: utf-8
"""Tests for native CPU/CUDA exact PR-AUC (Average Precision) early stopping and ASL convergence."""

import os

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

import falcata as flc
from falcata.basic import FalcataError
from falcata.diverse_ensemble import _member_valid_metric_kind
from falcata.ensemble import (
    _VALID_METRIC_BINARY_AP,
    _VALID_METRIC_BINARY_LOGLOSS,
    _VALID_METRIC_BINARY_LOGLOSS_CALIBRATED,
)

CUDA_ENABLED = os.environ.get("TASK") == "cuda"
cuda_only = pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA tests require TASK=cuda")
DEVICES = ["cpu", pytest.param("cuda", marks=cuda_only)]
_DET_PLAN = "auto,nonquant_deterministic:on"


def _make_imbalanced_data(n: int = 1200, pos_rate: float = 0.06, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 12)).astype(np.float32)
    logits = 1.6 * X[:, 0] - 1.3 * X[:, 1] + 0.9 * X[:, 2] * X[:, 3] + rng.normal(0.0, 0.6, size=n)
    thresh = np.quantile(logits, 1.0 - pos_rate)
    y = (logits >= thresh).astype(np.float32)
    return X, y


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("es_mode", ["per_fold", "mean"])
def test_ensemble_average_precision_exact_and_early_stopping(device, es_mode):
    X, y = _make_imbalanced_data(n=900, pos_rate=0.08, seed=11)
    rng = np.random.default_rng(123)
    w = rng.uniform(0.5, 2.5, size=len(y)).astype(np.float32)
    fids = (np.arange(len(y)) % 3).astype(np.uint8)
    ds = flc.Dataset(
        X, label=y, weight=w, params={"device_type": device, "feature_pre_filter": False, "verbose": -1}
    ).construct()

    params = {
        "objective": "binary",
        "metric": "average_precision",
        "device_type": device,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "verbose": -1,
    }
    ens_no_es = flc.Ensemble(params=params, members=flc.Bags(k=3, base_seed=7), num_boost_round=12).fit(
        ds,
        fold_ids=fids,
        early_stopping_rounds=0,
        return_oof=True,
        oof_raw_score=True,
        collect_valid_metrics=True,
    )
    vm = ens_no_es.valid_metrics_
    assert vm is not None
    assert vm.shape == (12, 3)
    assert np.all(np.isfinite(vm))
    assert np.all((vm >= 0.0) & (vm <= 1.0))

    # Verify final iteration AP matches sklearn.metrics.average_precision_score to 1e-11 on every fold.
    for f in range(3):
        val_mask = fids == f
        preds_f = ens_no_es.oof_predictions_[val_mask]
        expected_ap = float(average_precision_score(y[val_mask], preds_f, sample_weight=w[val_mask]))
        assert vm[-1, f] == pytest.approx(expected_ap, abs=1e-11)

    # Verify higher-is-better early stopping picks the exact argmax iteration and matches OOF snapshots.
    ens_es = flc.Ensemble(params=params, members=flc.Bags(k=3, base_seed=7), num_boost_round=25).fit(
        ds,
        fold_ids=fids,
        early_stopping_rounds=4,
        early_stopping_mode=es_mode,
        return_oof=True,
        oof_raw_score=True,
        collect_valid_metrics=True,
    )
    assert ens_es.valid_metrics_ is not None
    if es_mode == "per_fold":
        for f in range(3):
            bi = ens_es.best_iterations_[f]
            assert 1 <= bi <= ens_es.valid_metrics_.shape[0]
            col = ens_es.valid_metrics_[: min(ens_es.valid_metrics_.shape[0], bi + 4), f]
            assert ens_es.valid_metrics_[bi - 1, f] == pytest.approx(float(np.max(col)), abs=1e-12)
            val_mask = fids == f
            snap_ap = float(
                average_precision_score(y[val_mask], ens_es.oof_predictions_[val_mask], sample_weight=w[val_mask])
            )
            assert snap_ap == pytest.approx(ens_es.valid_metrics_[bi - 1, f], abs=1e-11)
    else:
        gbi = ens_es.global_best_iteration_
        assert 1 <= gbi <= ens_es.valid_metrics_.shape[0]
        mean_curve = np.mean(ens_es.valid_metrics_, axis=1)
        assert mean_curve[gbi - 1] == pytest.approx(float(np.max(mean_curve)), abs=1e-12)


@cuda_only
def test_average_precision_cpu_cuda_deterministic_parity_with_ties():
    """Deterministic CUDA plan matches CPU tie-aware weighted AP closely on heavy-tie discrete features."""
    rng = np.random.default_rng(77)
    X = rng.integers(0, 3, size=(600, 4)).astype(np.float32)
    y = ((X[:, 0] == 2) & (X[:, 1] >= 1)).astype(np.float32)
    y[rng.choice(len(y), size=20, replace=False)] = 1.0
    w = rng.uniform(0.5, 2.0, size=len(y)).astype(np.float32)
    fids = (np.arange(len(y)) % 3).astype(np.uint8)
    ds_cpu = flc.Dataset(
        X, label=y, weight=w, params={"device_type": "cpu", "feature_pre_filter": False, "verbose": -1}
    ).construct()
    ds_gpu = flc.Dataset(
        X, label=y, weight=w, params={"device_type": "cuda", "feature_pre_filter": False, "verbose": -1}
    ).construct()

    base = {
        "objective": "binary",
        "metric": "average_precision",
        "max_depth": 3,
        "num_leaves": 7,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "verbose": -1,
    }
    ens_cpu = flc.Ensemble(
        params={**base, "device_type": "cpu"}, members=flc.Bags(k=3, base_seed=5), num_boost_round=10
    ).fit(
        ds_cpu,
        fold_ids=fids,
        early_stopping_rounds=0,
        return_oof=True,
        oof_raw_score=True,
        collect_valid_metrics=True,
    )
    ens_gpu = flc.Ensemble(
        params={**base, "device_type": "cuda", "cuda_plan": _DET_PLAN},
        members=flc.Bags(k=3, base_seed=5),
        num_boost_round=10,
    ).fit(
        ds_gpu,
        fold_ids=fids,
        early_stopping_rounds=0,
        return_oof=True,
        oof_raw_score=True,
        collect_valid_metrics=True,
    )
    assert ens_cpu.valid_metrics_ is not None
    assert ens_gpu.valid_metrics_ is not None
    for ens in (ens_cpu, ens_gpu):
        for f in range(3):
            m = fids == f
            ap_ref = float(average_precision_score(y[m], ens.oof_predictions_[m], sample_weight=w[m]))
            assert ens.valid_metrics_[-1, f] == pytest.approx(ap_ref, abs=1e-11)
    assert np.max(np.abs(ens_cpu.valid_metrics_ - ens_gpu.valid_metrics_)) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_average_precision_perfect_ranking_stays_exact_one_and_stops_at_iter1(device):
    """All-positive and perfectly separated folds must yield exact AP=1.0 without FP drift resetting patience."""
    rng = np.random.default_rng(101)
    n = 300
    X = rng.normal(size=(n, 4)).astype(np.float32)
    fids = (np.arange(n) % 3).astype(np.uint8)

    # Case 1: Perfectly linearly separable dataset (X[:, 0] > 0 iff y == 1).
    y_sep = (X[:, 0] > 0.0).astype(np.float32)
    ds_sep = flc.Dataset(
        X, label=y_sep, params={"device_type": device, "feature_pre_filter": False, "verbose": -1}
    ).construct()
    ens_sep = flc.Ensemble(
        params={
            "objective": "binary",
            "metric": "average_precision",
            "device_type": device,
            "max_depth": 2,
            "num_leaves": 4,
            "learning_rate": 0.2,
            "min_data_in_leaf": 5,
            "verbose": -1,
        },
        members=flc.Bags(k=3, base_seed=1),
        num_boost_round=20,
    ).fit(ds_sep, fold_ids=fids, early_stopping_rounds=4, early_stopping_mode="per_fold", collect_valid_metrics=True)
    assert ens_sep.valid_metrics_ is not None
    assert np.all(ens_sep.valid_metrics_ <= 1.0)
    assert all(bi == 1 for bi in ens_sep.best_iterations_)

    # Case 2: Fold 0 is 100% positive (100 rows) -> exact AP == 1.0 every iteration, best_iter == 1.
    y_allpos = (X[:, 0] > 0.5).astype(np.float32)
    y_allpos[fids == 0] = 1.0
    ds_allpos = flc.Dataset(
        X, label=y_allpos, params={"device_type": device, "feature_pre_filter": False, "verbose": -1}
    ).construct()
    ens_allpos = flc.Ensemble(
        params={
            "objective": "binary",
            "metric": "average_precision",
            "device_type": device,
            "max_depth": 3,
            "num_leaves": 7,
            "learning_rate": 0.1,
            "min_data_in_leaf": 5,
            "verbose": -1,
        },
        members=flc.Bags(k=3, base_seed=2),
        num_boost_round=15,
    ).fit(ds_allpos, fold_ids=fids, early_stopping_rounds=3, early_stopping_mode="per_fold", collect_valid_metrics=True)
    assert ens_allpos.valid_metrics_ is not None
    assert np.all(ens_allpos.valid_metrics_[:, 0] == 1.0)
    assert ens_allpos.best_iterations_[0] == 1


@cuda_only
def test_average_precision_cuda_oblivious_bagged_and_multiwave_mean_es():
    """Exercises CUDA Phase-2 multi-threaded oblivious+bagging workers and K>16 multi-wave mean-ES OOF snapshots."""
    X, y = _make_imbalanced_data(n=900, pos_rate=0.08, seed=55)
    fids = (np.arange(len(y)) % 3).astype(np.uint8)
    ds = flc.Dataset(X, label=y, params={"device_type": "cuda", "feature_pre_filter": False, "verbose": -1}).construct()

    # 1) Oblivious ASL members WITH dynamic bagging + mixed leaf-wise members (Phase 1 -> Phase 2 transition).
    mixed_members = [
        {"max_depth": 4, "num_leaves": 15, "bagging_fraction": 0.8, "bagging_freq": 1, "bagging_seed": f}
        for f in range(3)
    ] + [
        {
            "tree_growth": "oblivious",
            "max_depth": 4,
            "num_leaves": 16,
            "asl_gamma_neg": 2.0,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "bagging_seed": 100 + f,
        }
        for f in range(3)
    ]
    ens_ob = flc.Ensemble(
        params={
            "objective": "binary",
            "metric": "average_precision",
            "device_type": "cuda",
            "learning_rate": 0.08,
            "min_data_in_leaf": 10,
            "verbose": -1,
        },
        members=mixed_members,
        num_boost_round=20,
    ).fit(
        ds,
        fold_ids=fids,
        member_fold_ids=[0, 1, 2, 0, 1, 2],
        member_oof_groups=[0, 0, 0, 1, 1, 1],
        early_stopping_rounds=5,
        early_stopping_mode="per_fold",
        return_oof=True,
        oof_raw_score=True,
        collect_valid_metrics=True,
    )
    assert ens_ob.valid_metrics_ is not None
    assert ens_ob.oof_predictions_ is not None
    for idx in range(6):
        f = idx % 3
        grp = idx // 3
        bi = ens_ob.best_iterations_[idx]
        assert 1 <= bi <= ens_ob.valid_metrics_.shape[0]
        m = fids == f
        snap_ap = float(average_precision_score(y[m], ens_ob.oof_predictions_[grp, m]))
        assert snap_ap == pytest.approx(ens_ob.valid_metrics_[bi - 1, idx], abs=1e-11)

    # 2) K=18 (> kMaxConcurrentSlots=16) multi-wave mean-ES with grouped OOF snapshot verification.
    member_dicts = [{"max_depth": 3, "num_leaves": 7, "bagging_seed": i} for i in range(18)]
    member_fids = [i % 3 for i in range(18)]
    member_grps = [i // 3 for i in range(18)]
    ens_mw = flc.Ensemble(
        params={
            "objective": "binary",
            "metric": "average_precision",
            "device_type": "cuda",
            "learning_rate": 0.1,
            "min_data_in_leaf": 10,
            "verbose": -1,
        },
        members=member_dicts,
        num_boost_round=15,
    ).fit(
        ds,
        fold_ids=fids,
        member_fold_ids=member_fids,
        member_oof_groups=member_grps,
        early_stopping_rounds=4,
        early_stopping_mode="mean",
        return_oof=True,
        oof_raw_score=True,
        collect_valid_metrics=True,
    )
    assert ens_mw.valid_metrics_ is not None
    assert ens_mw.oof_predictions_ is not None
    gbi = ens_mw.global_best_iteration_
    assert gbi >= 1
    mean_curve = np.mean(ens_mw.valid_metrics_, axis=1)
    assert mean_curve[gbi - 1] == pytest.approx(float(np.max(mean_curve)), abs=1e-12)
    for k in range(18):
        f = member_fids[k]
        g = member_grps[k]
        m = fids == f
        snap_ap = float(average_precision_score(y[m], ens_mw.oof_predictions_[g, m]))
        assert snap_ap == pytest.approx(ens_mw.valid_metrics_[gbi - 1, k], abs=1e-11)


@pytest.mark.parametrize("device", DEVICES)
def test_average_precision_zero_pos_zero_weight_and_mixed_direction_guard(device):
    X, y = _make_imbalanced_data(n=300, pos_rate=0.1, seed=19)
    fids = (np.arange(len(y)) % 3).astype(np.uint8)
    y_z = y.copy()
    y_z[fids == 0] = 0.0  # fold 0 has zero positives -> AP must be 0.0 without NaN/crash
    ds = flc.Dataset(
        X, label=y_z, params={"device_type": device, "feature_pre_filter": False, "verbose": -1}
    ).construct()
    params = {
        "objective": "binary",
        "metric": "average_precision",
        "device_type": device,
        "num_leaves": 7,
        "learning_rate": 0.1,
        "min_data_in_leaf": 5,
        "verbose": -1,
    }
    ens = flc.Ensemble(params=params, members=flc.Bags(k=3, base_seed=3), num_boost_round=8).fit(
        ds, fold_ids=fids, early_stopping_rounds=3, early_stopping_mode="per_fold", collect_valid_metrics=True
    )
    assert ens.valid_metrics_ is not None
    assert np.all(ens.valid_metrics_[:, 0] == 0.0)
    assert np.all(np.isfinite(ens.valid_metrics_))

    # Zero-weight validation fold: excluded from mean-ES identically on CPU and CUDA.
    w_zero_val = np.ones(len(y), dtype=np.float32)
    w_zero_val[fids != 2] = 0.0  # folds 0 and 1 have zero weight; fold 2 holds all weight
    ds_zw = flc.Dataset(
        X, label=y, weight=w_zero_val, params={"device_type": device, "feature_pre_filter": False, "verbose": -1}
    ).construct()
    ens_zw = flc.Ensemble(params=params, members=[{"max_depth": 3}, {"max_depth": 3}], num_boost_round=8).fit(
        ds_zw,
        fold_ids=fids,
        member_fold_ids=[0, 1],
        early_stopping_rounds=3,
        early_stopping_mode="mean",
        collect_valid_metrics=True,
    )
    assert ens_zw.global_best_iteration_ == 0
    assert ens_zw.valid_metrics_ is not None
    assert ens_zw.valid_metrics_.shape[0] == 8

    # Mixing lower-is-better and higher-is-better metrics under early_stopping_mode="mean" must fail fast.
    with pytest.raises(FalcataError, match="opposite optimization direction"):
        flc.Ensemble(
            params={**params, "metric": "binary_logloss"},
            members=flc.Bags(k=3, base_seed=3),
            num_boost_round=5,
        ).fit(
            ds,
            fold_ids=fids,
            member_valid_metric_kinds=[
                _VALID_METRIC_BINARY_LOGLOSS,
                _VALID_METRIC_BINARY_AP,
                _VALID_METRIC_BINARY_LOGLOSS,
            ],
            early_stopping_rounds=2,
            early_stopping_mode="mean",
        )


@cuda_only
def test_batched_cuda_cv_average_precision_and_zero_pos_fallback():
    X, y = _make_imbalanced_data(n=600, pos_rate=0.1, seed=31)
    ds = flc.Dataset(X, label=y, params={"device_type": "cuda", "feature_pre_filter": False, "verbose": -1})
    hist = flc.cv(
        {
            "objective": "binary",
            "device_type": "cuda",
            "num_leaves": 15,
            "learning_rate": 0.1,
            "min_data_in_leaf": 10,
            "verbose": -1,
        },
        ds,
        num_boost_round=15,
        nfold=3,
        metrics="average_precision",
        batched=True,
        callbacks=[flc.early_stopping(5, verbose=False)],
    )
    assert "valid average_precision-mean" in hist
    vals = hist["valid average_precision-mean"]
    assert len(vals) >= 1
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert vals[-1] >= vals[0] - 1e-6

    # Zero-positive fold: batched="auto" must match batched=False (ordinary LightGBM convention).
    fids = (np.arange(len(y)) % 3).astype(np.uint8)
    y_zero = y.copy()
    y_zero[fids == 0] = 0.0
    folds = [(np.flatnonzero(fids != f), np.flatnonzero(fids == f)) for f in range(3)]
    ds_z1 = flc.Dataset(X, label=y_zero, params={"device_type": "cuda", "feature_pre_filter": False, "verbose": -1})
    ds_z2 = flc.Dataset(X, label=y_zero, params={"device_type": "cuda", "feature_pre_filter": False, "verbose": -1})
    p_det = {
        "objective": "binary",
        "device_type": "cuda",
        "cuda_plan": _DET_PLAN,
        "num_leaves": 7,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "verbose": -1,
    }
    h_auto = flc.cv(p_det, ds_z1, num_boost_round=5, folds=folds, metrics="average_precision", batched="auto")
    h_ord = flc.cv(p_det, ds_z2, num_boost_round=5, folds=folds, metrics="average_precision", batched=False)
    np.testing.assert_allclose(
        h_auto["valid average_precision-mean"], h_ord["valid average_precision-mean"], rtol=1e-12, atol=1e-12
    )


def test_member_valid_metric_kind_selector_dispatch():
    sp_std = flc.ModelSpec("gbdt_balanced", {"max_depth": 6})
    sp_asl = flc.ModelSpec("gbdt_asl_neg2", {"max_depth": 6, "asl_gamma_neg": 2.0})
    sp_rus = flc.ModelSpec("gbdt_rus", {"max_depth": 6}, rows=flc.BalancedRUS())

    assert (
        _member_valid_metric_kind("binary", sp_std, sp_std.params, selector="nn_logistic")
        == _VALID_METRIC_BINARY_LOGLOSS
    )
    assert (
        _member_valid_metric_kind("binary", sp_asl, sp_asl.params, selector="nn_logistic")
        == _VALID_METRIC_BINARY_LOGLOSS_CALIBRATED
    )
    assert (
        _member_valid_metric_kind("binary", sp_std, sp_std.params, selector="pr_auc_blend")
        == _VALID_METRIC_BINARY_LOGLOSS
    )
    assert (
        _member_valid_metric_kind("binary", sp_asl, sp_asl.params, selector="pr_auc_blend")
        == _VALID_METRIC_BINARY_LOGLOSS_CALIBRATED
    )
    assert (
        _member_valid_metric_kind("binary", sp_rus, sp_rus.params, selector="pr_auc_blend")
        == _VALID_METRIC_BINARY_LOGLOSS_CALIBRATED
    )
    assert (
        _member_valid_metric_kind("binary", sp_std, sp_std.params, selector="caruana_pr_auc") == _VALID_METRIC_BINARY_AP
    )
    assert (
        _member_valid_metric_kind("binary", sp_asl, sp_asl.params, selector="caruana_pr_auc_calibrated")
        == _VALID_METRIC_BINARY_AP
    )
