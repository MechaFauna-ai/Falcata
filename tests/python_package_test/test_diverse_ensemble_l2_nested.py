# coding: utf-8
"""Tests for outer-label isolation in DiverseEnsemble nested L2 residual stacker evaluation (#1054)."""

import os
import pickle
import warnings

import numpy as np
import pytest
from scipy import sparse

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK") != "cuda",
    reason="CUDA tests require TASK=cuda",
)


def _regression_fixture(n=900, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] ** 2 + rng.normal(size=n)).astype(np.float32)
    f = np.arange(n, dtype=np.int32) % 3
    return X, y, f


def _binary_fixture(n=900, seed=43):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    logits = 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.6 * X[:, 0] * X[:, 1] + 0.5 * rng.normal(size=n)
    y = (logits > 0.0).astype(np.float32)
    f = np.arange(n, dtype=np.int32) % 3
    return X, y, f


def test_l2_eval_mode_validation():
    with pytest.raises(ValueError, match="l2_eval_mode"):
        flc.DiverseEnsemble(task="regression", l2_eval_mode="invalid")


def test_nested_l2_isolates_outer_fold_labels_regression_cpu():
    """Exact #1054 perturbation test on CPU: changing fold 0 labels leaves fold 0 pre-gate L1 & L2 untouched."""
    X, y, f = _regression_fixture(n=900, seed=42)
    specs = [flc.ModelSpec(name=str(d), params={"max_depth": d, "num_leaves": 2**d}) for d in (2, 4)]

    def fit_mode(labels, mode):
        return flc.DiverseEnsemble(
            task="regression",
            specs=specs,
            nfold=3,
            num_boost_round=30,
            early_stopping_rounds=0,
            meta_learner="gbdt_residual",
            l2_eval_mode=mode,
            selector="nn_ridge",
            include_oblique=False,
            device_type="cpu",
            base_params={"num_threads": 2},
            seed=11,
        ).fit(X, labels, fold_ids=f)

    y_pert = y + 0.5 * (f == 0).astype(np.float32)
    m_base = fit_mode(y, "nested")
    m_pert = fit_mode(y_pert, "nested")

    assert m_base.l2_eval_mode_ == "nested"
    assert m_pert.l2_eval_mode_ == "nested"
    assert m_base.l2_nested_l1_oof_ is not None
    assert m_base.l2_nested_l2_oof_ is not None
    assert m_pert.l2_nested_l1_oof_ is not None
    assert m_pert.l2_nested_l2_oof_ is not None
    assert m_base.l2_nested_l1_metric_ is not None
    assert m_base.l2_nested_l2_metric_ is not None
    assert m_base.l2_oof_metric_ == pytest.approx(m_base.l2_nested_l2_metric_)
    # Ensure L2 actually produced a non-trivial residual correction (non-vacuous coverage).
    assert np.max(np.abs(m_base.l2_nested_l2_oof_ - m_base.l2_nested_l1_oof_)) > 1e-4

    # Pre-gate L1 and L2 predictions on fold 0 must be strictly invariant to fold 0 label perturbations.
    np.testing.assert_allclose(m_base.l2_nested_l1_oof_[f == 0], m_pert.l2_nested_l1_oof_[f == 0], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(m_base.l2_nested_l2_oof_[f == 0], m_pert.l2_nested_l2_oof_[f == 0], atol=0.0, rtol=0.0)

    # Fold 0 labels changed, so predictions on folds != 0 (whose training sets include fold 0) do change.
    assert np.max(np.abs(m_base.l2_nested_l1_oof_[f != 0] - m_pert.l2_nested_l1_oof_[f != 0])) > 1e-3

    # Verify fast mode still works and cleanly distinguishes its diagnostics.
    m_fast = fit_mode(y, "fast")
    assert m_fast.l2_eval_mode_ == "fast"
    assert m_fast.l2_nested_l1_oof_ is None
    assert m_fast.l2_nested_l2_oof_ is None
    assert m_fast.l2_nested_l1_metric_ is None
    assert m_fast.l2_nested_l2_metric_ is None
    assert m_fast.l2_oof_metric_ is not None


def test_nested_l2_isolates_outer_fold_labels_binary_and_groups_cpu():
    """Verify nested L2 isolation on binary classification with groups, n_repeats > 1, and 2-fold CV."""
    X, y, _ = _binary_fixture(n=900, seed=43)
    groups = np.repeat(np.arange(30, dtype=np.int32), 30)
    f = (groups % 3).astype(np.int32)
    specs = [flc.ModelSpec(name=str(d), params={"max_depth": d, "num_leaves": 2**d}) for d in (2, 4)]

    def fit_bin(labels, *, use_groups=True, nfold=3, fold_ids=f, n_repeats=1):
        return flc.DiverseEnsemble(
            task="binary",
            specs=specs,
            nfold=nfold,
            n_repeats=n_repeats,
            num_boost_round=25,
            early_stopping_rounds=0,
            meta_learner="gbdt_residual",
            l2_eval_mode="nested",
            selector="nn_logistic",
            include_oblique=False,
            imbalance=False,
            device_type="cpu",
            base_params={"num_threads": 2},
            seed=17,
        ).fit(X, labels, fold_ids=fold_ids, groups=groups if use_groups else None)

    y_pert = y.copy()
    y_pert[f == 0] = 1.0 - y_pert[f == 0]
    m1 = fit_bin(y)
    m2 = fit_bin(y_pert)

    assert m1.l2_eval_mode_ == "nested"
    np.testing.assert_allclose(m1.l2_nested_l1_oof_[f == 0], m2.l2_nested_l1_oof_[f == 0], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(m1.l2_nested_l2_oof_[f == 0], m2.l2_nested_l2_oof_[f == 0], atol=0.0, rtol=0.0)

    # Re-optimizing the threshold with the same metric must remain consistent when nested L2 is active.
    if m1.l2_applied_:
        thr_before = m1.optimal_threshold_
        m1.optimize_threshold(metric=m1.threshold_metric, beta=m1.threshold_beta)
        assert m1.optimal_threshold_ == pytest.approx(thr_before)

    # groups + n_repeats=2 without explicit fold_ids must stay group-clean (seed_bagging, never true_repeated).
    m_rep = fit_bin(y, use_groups=True, nfold=3, fold_ids=None, n_repeats=2)
    assert m_rep.repeated_cv_mode_ == "seed_bagging"
    assert m_rep.l2_eval_mode_ == "nested"
    for g in np.unique(groups):
        assert np.unique(m_rep.fold_ids_[groups == g]).size == 1

    # Also test groups-only 2-fold outer CV + pickle roundtrip.
    m_2fold = fit_bin(y, use_groups=True, nfold=2, fold_ids=None)
    assert m_2fold.l2_eval_mode_ == "nested"
    assert m_2fold.l2_nested_l1_oof_ is not None
    assert m_2fold.l2_nested_l2_oof_ is not None
    for g in np.unique(groups):
        assert np.unique(m_2fold.fold_ids_[groups == g]).size == 1
    restored = pickle.loads(pickle.dumps(m_2fold))
    np.testing.assert_allclose(restored.predict(X[:50]), m_2fold.predict(X[:50]), rtol=1e-12, atol=1e-12)


def test_nested_l2_group_validation_infeasible_groups_coo_and_time_limit():
    """Verify group-split rejection, 2-group infeasible skip, COO sparse slicing, and time_limit safety."""
    X, y, f = _regression_fixture(n=600, seed=55)
    specs = [flc.ModelSpec(name=str(d), params={"max_depth": d, "num_leaves": 2**d}) for d in (2, 4)]

    # 1. Explicit fold_ids that splits groups must raise ValueError.
    bad_groups = np.repeat(np.arange(10, dtype=np.int32), 60)
    with pytest.raises(ValueError, match="splits at least one group"):
        flc.DiverseEnsemble(
            task="regression",
            specs=specs,
            nfold=3,
            num_boost_round=10,
            early_stopping_rounds=0,
            meta_learner="gbdt_residual",
            l2_eval_mode="nested",
            selector="nn_ridge",
            include_oblique=False,
            device_type="cpu",
            base_params={"num_threads": 2},
            seed=5,
        ).fit(X, y, fold_ids=f, groups=bad_groups)

    # 2. Only 2 unique groups: nested inner split on each fold has 1 group, so nested L2 must skip cleanly
    #    rather than splitting a single group at row level.
    two_groups = np.repeat(np.arange(2, dtype=np.int32), 300)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m_two = flc.DiverseEnsemble(
            task="regression",
            specs=specs,
            nfold="auto",
            num_boost_round=10,
            early_stopping_rounds=0,
            meta_learner="gbdt_residual",
            l2_eval_mode="nested",
            selector="nn_ridge",
            include_oblique=False,
            device_type="cpu",
            base_params={"num_threads": 2},
            seed=5,
        ).fit(X, y, groups=two_groups)
    assert m_two.nfold_ == 2
    assert not m_two.l2_applied_
    assert any("fewer than 2 unique groups" in str(w.message) for w in rec)

    # 3. COO sparse matrix slicing works cleanly even when L2 is ACCEPTED and refitted on full COO X.
    X_coo_base, y_coo_base, f_coo = _regression_fixture(n=900, seed=42)
    X_coo = sparse.coo_matrix(X_coo_base)
    m_coo = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=30,
        early_stopping_rounds=0,
        meta_learner="gbdt_residual",
        l2_eval_mode="nested",
        selector="nn_ridge",
        include_oblique=False,
        device_type="cpu",
        base_params={"num_threads": 2},
        seed=11,
    ).fit(X_coo, y_coo_base, fold_ids=f_coo)
    assert m_coo.l2_eval_mode_ == "nested"
    assert m_coo.l2_applied_ is True
    assert np.all(np.isfinite(m_coo.predict(X_coo.tocsr()[:20])))

    # 4. Expired deadline during nested L2 evaluation preserves L1 cleanly without crashing.
    m_tl = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=12,
        early_stopping_rounds=0,
        meta_learner="gbdt_residual",
        l2_eval_mode="nested",
        selector="nn_ridge",
        include_oblique=False,
        device_type="cpu",
        base_params={"num_threads": 2},
        seed=5,
    ).fit(X, y, fold_ids=f)
    # Directly exercise expired-deadline path on _fit_l2_residual_stacker_nested.
    m_tl.l2_applied_ = False
    m_tl.time_limit_reached_ = False
    m_tl._fit_l2_residual_stacker_nested(X, X, y, m_tl.fold_ids_, dict(m_tl._l2_fit_base_params_), [], deadline=0.0)
    assert m_tl.time_limit_reached_ is True
    assert m_tl.l2_applied_ is False
    assert np.all(np.isfinite(m_tl.predict(X[:20])))


@_REQUIRES_CUDA
def test_nested_l2_isolates_outer_fold_labels_regression_cuda():
    """Deterministic perturbation test on CUDA covering outer-fold L1 & L2 isolation."""
    X, y, f = _regression_fixture(n=900, seed=42)
    specs = [flc.ModelSpec(name=str(d), params={"max_depth": d, "num_leaves": 2**d}) for d in (2, 4)]

    def fit_cuda(labels):
        return flc.DiverseEnsemble(
            task="regression",
            specs=specs,
            nfold=3,
            num_boost_round=30,
            early_stopping_rounds=0,
            meta_learner="gbdt_residual",
            l2_eval_mode="nested",
            selector="nn_ridge",
            include_oblique=False,
            device_type="cuda",
            base_params={"cuda_plan": "auto,nonquant_deterministic:on"},
            seed=11,
        ).fit(X, labels, fold_ids=f)

    y_pert = y + 0.5 * (f == 0).astype(np.float32)
    m_base = fit_cuda(y)
    m_pert = fit_cuda(y_pert)

    assert m_base.l2_eval_mode_ == "nested"
    assert m_base.l2_nested_l1_oof_ is not None
    assert m_base.l2_nested_l2_oof_ is not None
    assert np.max(np.abs(m_base.l2_nested_l2_oof_ - m_base.l2_nested_l1_oof_)) > 1e-4
    np.testing.assert_allclose(m_base.l2_nested_l1_oof_[f == 0], m_pert.l2_nested_l1_oof_[f == 0], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(m_base.l2_nested_l2_oof_[f == 0], m_pert.l2_nested_l2_oof_[f == 0], atol=1e-6, rtol=1e-6)
    assert np.max(np.abs(m_base.l2_nested_l1_oof_[f != 0] - m_pert.l2_nested_l1_oof_[f != 0])) > 1e-3
