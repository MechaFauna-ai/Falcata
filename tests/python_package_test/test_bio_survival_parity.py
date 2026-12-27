# coding: utf-8
"""Parity and correctness tests for bioinformatics survival features (PR #5 / #1103)."""

import os
import pickle

import numpy as np
import pytest
from scipy import sparse

import falcata as flc

try:
    from sksurv.metrics import concordance_index_ipcw as sksurv_uno_c_index
    from sksurv.metrics import integrated_brier_score as sksurv_ibs
    from sksurv.util import Surv

    HAS_SKSURV = True
except ImportError:
    HAS_SKSURV = False


HAS_CUDA = os.environ.get("TASK") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _make_survival_data(n: int = 300, p: int = 12, seed: int = 42, add_nans: bool = False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    lin = 1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.6 * X[:, 2]
    event_time = rng.exponential(scale=np.exp(-lin))
    censor_time = rng.exponential(scale=2.5, size=n)
    time = np.minimum(event_time, censor_time).astype(np.float64) + 1e-3
    event = (event_time <= censor_time).astype(np.uint8)
    if add_nans:
        mask = rng.random(X.shape) < 0.08
        X[mask] = np.nan
    return X, time, event


def _hand_nelson_aalen_km(time: np.ndarray, event: np.ndarray, time_grid: np.ndarray):
    """Exact reference Nelson-Aalen CHF and Kaplan-Meier survival curve evaluated on time_grid."""
    uniq_t = np.unique(time[event == 1])
    chf = np.zeros_like(time_grid, dtype=np.float64)
    surv = np.ones_like(time_grid, dtype=np.float64)
    cum_h = 0.0
    s = 1.0
    t_idx = 0
    for m, knot in enumerate(time_grid):
        while t_idx < len(uniq_t) and uniq_t[t_idx] <= knot:
            tk = uniq_t[t_idx]
            at_risk = float(np.sum(time >= tk))
            d_k = float(np.sum((time == tk) & (event == 1)))
            if d_k > 0.0 and at_risk > 0.0:
                haz = d_k / at_risk
                cum_h += haz
                s *= max(0.0, 1.0 - haz)
            t_idx += 1
        chf[m] = cum_h
        surv[m] = s
    return chf, surv


@pytest.mark.parametrize("device", DEVICES)
def test_exact_hand_computed_nelson_aalen_fixed_tree(device):
    """Survival & CHF curves for a fixed 1-split tree must match hand-computed Nelson-Aalen / KM."""
    rng = np.random.default_rng(123)
    n = 120
    # Single binary feature guarantees an exact deterministic partition X[:, 0] <= 0.5 vs > 0.5.
    x = np.concatenate([np.zeros(60, dtype=np.float32), np.ones(60, dtype=np.float32)])
    X = x[:, None]
    t0 = rng.exponential(scale=5.0, size=60)
    t1 = rng.exponential(scale=1.0, size=60)
    time = np.concatenate([t0, t1]).astype(np.float64)
    event = (rng.random(n) < 0.75).astype(np.uint8)

    rsf = flc.RandomSurvivalForest(
        n_estimators=1,
        max_depth=1,
        max_leaves=2,
        min_samples_leaf=5,
        min_events_leaf=2,
        criterion="logrank",
        bootstrap=False,
        subsample_fraction=1.0,
        max_time_grid=0,
        device=device,
        random_state=7,
    )
    rsf.fit(X, time, event)
    tgrid = rsf.time_grid_

    chf_pred = rsf.predict_cumulative_hazard_function(np.array([[0.0], [1.0]], dtype=np.float32))
    surv_pred = rsf.predict_survival_function(np.array([[0.0], [1.0]], dtype=np.float32))

    chf0, surv0 = _hand_nelson_aalen_km(time[:60], event[:60], tgrid)
    chf1, surv1 = _hand_nelson_aalen_km(time[60:], event[60:], tgrid)

    np.testing.assert_allclose(chf_pred[0], chf0, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(chf_pred[1], chf1, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(surv_pred[0], surv0, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(surv_pred[1], surv1, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_c_index_split_matches_bruteforce_harrell(device):
    """Exact O(N) c_index root split must select the exact argmax of brute-force |C - 0.5|."""
    rng = np.random.default_rng(99)
    n = 90
    # 4 discrete binary features with distinct survival separations so argmax is unique.
    X = np.zeros((n, 4), dtype=np.float32)
    for j in range(4):
        X[:, j] = rng.integers(0, 2, size=n).astype(np.float32)
    # Feature 2 drives strong separation; feature 0 has weak separation.
    rate = np.exp(1.8 * X[:, 2] + 0.3 * X[:, 0])
    time = rng.exponential(scale=1.0 / rate).astype(np.float64)
    event = (rng.random(n) < 0.7).astype(np.uint8)

    # Brute-force |Harrell's C(L > R) - 0.5| for each binary feature.
    bf_scores = []
    for j in range(4):
        c_val = flc.concordance_index(time, event, X[:, j].astype(np.float64))
        bf_scores.append(abs(c_val - 0.5))
    best_feat = int(np.argmax(bf_scores))

    rsf = flc.RandomSurvivalForest(
        n_estimators=1,
        max_depth=1,
        max_leaves=2,
        min_samples_leaf=5,
        min_events_leaf=2,
        criterion="c_index",
        bootstrap=False,
        subsample_fraction=1.0,
        colsample_fraction=1.0,
        device=device,
        random_state=42,
    )
    rsf.fit(X, time, event)
    assert int(np.argmax(rsf.feature_importances_)) == best_feat
    assert rsf.feature_importances_[best_feat] == pytest.approx(1.0)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
@pytest.mark.parametrize("criterion", ["c_index", "maxstat"])
@pytest.mark.parametrize("add_nans", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_cpu_cuda_exact_parity_new_criteria(criterion, add_nans, weighted):
    """CPU and CUDA must produce identical trees and predictions for c_index and maxstat."""
    X, time, event = _make_survival_data(n=260, p=12, seed=2026, add_nans=add_nans)
    rng = np.random.default_rng(77)
    sw = rng.uniform(0.3, 3.0, size=X.shape[0]) if weighted else None

    kwargs = {
        "n_estimators": 20,
        "max_depth": 5,
        "max_leaves": 16,
        "min_samples_leaf": 8,
        "min_events_leaf": 2,
        "criterion": criterion,
        "oob_score": True,
        "random_state": 1337,
    }
    m_cpu = flc.RandomSurvivalForest(device="cpu", **kwargs).fit(X, time, event, sample_weight=sw)
    m_gpu = flc.RandomSurvivalForest(device="cuda", **kwargs).fit(X, time, event, sample_weight=sw)

    np.testing.assert_allclose(m_cpu.predict(X), m_gpu.predict(X), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        m_cpu.predict_survival_function(X),
        m_gpu.predict_survival_function(X),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(m_cpu.feature_importances_, m_gpu.feature_importances_, rtol=1e-10, atol=1e-10)
    assert m_cpu.oob_score_ == pytest.approx(m_gpu.oob_score_, abs=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_maxstat_unbiased_selection_and_alpha_threshold(device):
    """maxstat must debias high-cardinality noise relative to a true binary signal and respect alpha."""
    rng = np.random.default_rng(55)
    n = 400
    # 1 true binary feature + 15 continuous pure-noise features with 255 distinct bins each.
    X = rng.normal(size=(n, 16)).astype(np.float32)
    X[:, 0] = rng.integers(0, 2, size=n).astype(np.float32)
    time = rng.exponential(scale=np.where(X[:, 0] > 0.5, 0.4, 2.0)).astype(np.float64)
    event = (rng.random(n) < 0.8).astype(np.uint8)

    rsf = flc.RandomSurvivalForest(
        n_estimators=40,
        max_depth=4,
        min_samples_leaf=10,
        min_events_leaf=3,
        criterion="maxstat",
        maxstat_minprop=0.1,
        maxstat_alpha=0.2,
        device=device,
        random_state=42,
    ).fit(X, time, event)
    assert int(np.argmax(rsf.feature_importances_)) == 0
    assert rsf.score(X, time, event) > 0.65

    # Strict alpha on pure noise should suppress splits (risk constant / near-constant).
    X_noise = rng.normal(size=(150, 8)).astype(np.float32)
    t_noise = rng.exponential(scale=1.0, size=150).astype(np.float64)
    e_noise = (rng.random(150) < 0.7).astype(np.uint8)
    rsf_strict = flc.RandomSurvivalForest(
        n_estimators=10,
        max_depth=4,
        criterion="maxstat",
        maxstat_alpha=1e-6,
        device=device,
        random_state=11,
    ).fit(X_noise, t_noise, e_noise)
    # With p <= 1e-6 on pure noise, nearly all trees stay stumps.
    assert np.std(rsf_strict.predict(X_noise)) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_block_forest_multiomics_cpu_and_cuda(device):
    """Multi-omics feature blocks with block_weights & block_mtry elevate clinical block & match CPU/CUDA."""
    rng = np.random.default_rng(2025)
    n = 280
    # Block 0: 5 clinical features (feat 0 & 1 informative)
    # Block 1: 120 omics noise features
    X_clin = rng.normal(size=(n, 5)).astype(np.float32)
    X_omics = rng.normal(size=(n, 120)).astype(np.float32)
    X = np.hstack([X_clin, X_omics])
    lin = 1.4 * X[:, 0] - 1.1 * X[:, 1]
    time = rng.exponential(scale=np.exp(-lin)).astype(np.float64) + 1e-3
    event = (rng.random(n) < 0.75).astype(np.uint8)

    blocks = [0] * 5 + [1] * 120
    rsf_blk = flc.RandomSurvivalForest(
        n_estimators=40,
        max_depth=5,
        min_samples_leaf=8,
        min_events_leaf=2,
        criterion="logrank",
        feature_blocks=blocks,
        block_weights=[5.0, 1.0],
        block_mtry=[3, 10],
        device=device,
        random_state=7,
    ).fit(X, time, event)

    clin_imp = float(np.sum(rsf_blk.feature_importances_[:5]))
    assert clin_imp > 0.70
    assert rsf_blk.score(X, time, event) > 0.78

    if HAS_CUDA and device == "cpu":
        rsf_gpu = flc.RandomSurvivalForest(
            n_estimators=40,
            max_depth=5,
            min_samples_leaf=8,
            min_events_leaf=2,
            criterion="logrank",
            feature_blocks=blocks,
            block_weights=[5.0, 1.0],
            block_mtry=[3, 10],
            device="cuda",
            random_state=7,
        ).fit(X, time, event)
        np.testing.assert_allclose(rsf_blk.predict(X), rsf_gpu.predict(X), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(rsf_blk.feature_importances_, rsf_gpu.feature_importances_, rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(not HAS_SKSURV, reason="scikit-survival not installed")
def test_uno_concordance_index_exact_parity_with_sksurv():
    """Uno's IPCW C-index must match sksurv.metrics.concordance_index_ipcw to < 1e-12."""
    rng = np.random.default_rng(314)
    n_tr, n_te = 300, 150
    tr_t = np.round(rng.exponential(scale=5.0, size=n_tr), 1) + 0.1
    tr_e = (rng.random(n_tr) < 0.65).astype(np.uint8)
    # Keep test times inside training range with intentional ties in time and risk.
    max_tr = float(np.max(tr_t))
    te_t = np.minimum(np.round(rng.exponential(scale=4.0, size=n_te), 1) + 0.1, max_tr - 0.1)
    te_e = (rng.random(n_te) < 0.65).astype(np.uint8)
    risk = np.round(-0.3 * te_t + rng.normal(scale=0.8, size=n_te), 2)

    y_tr = Surv.from_arrays(tr_e.astype(bool), tr_t)
    y_te = Surv.from_arrays(te_e.astype(bool), te_t)

    # Without tau
    ref_no_tau = sksurv_uno_c_index(y_tr, y_te, risk, tau=None, tied_tol=0.0)[0]
    flc_no_tau = flc.uno_concordance_index(tr_t, tr_e, te_t, te_e, risk)
    assert abs(flc_no_tau - ref_no_tau) < 1e-12

    # Structured-array interface + tau truncation
    tau = float(np.quantile(te_t, 0.75))
    ref_tau = sksurv_uno_c_index(y_tr, y_te, risk, tau=tau, tied_tol=0.0)[0]
    flc_tau = flc.uno_concordance_index(y_tr, None, y_te, None, risk, tau=tau)
    assert abs(flc_tau - ref_tau) < 1e-12


def test_cox_breslow_baseline_and_gbdt_cox_curves():
    """Breslow baseline H_0(t) must match hand calculation and produce valid GBDT Cox survival curves."""
    X, time, event = _make_survival_data(n=250, p=8, seed=88)
    X_tr, t_tr, e_tr = X[:180], time[:180], event[:180]
    X_te, t_te, e_te = X[180:], time[180:], event[180:]

    # Signed survival label convention for Falcata GBDT survival_cox: +t = event, -t = censored.
    y_tr = np.where(e_tr == 1, t_tr, -t_tr)
    dtr = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cpu"})
    bst = flc.train(
        {
            "objective": "survival_cox",
            "learning_rate": 0.05,
            "num_leaves": 15,
            "device_type": "cpu",
            "verbose": -1,
            "seed": 42,
        },
        dtr,
        num_boost_round=40,
    )
    eta_tr = bst.predict(X_tr, raw_score=True)
    eta_te = bst.predict(X_te, raw_score=True)

    tgrid, chf, surv = flc.cox_predict_survival_function(t_tr, e_tr, eta_tr, eta_te)
    assert chf.shape == (X_te.shape[0], tgrid.shape[0])
    assert surv.shape == chf.shape
    assert np.all(np.diff(tgrid) > 0.0)
    assert np.all(np.diff(chf, axis=1) >= -1e-12)
    assert np.all(np.diff(surv, axis=1) <= 1e-12)
    assert np.all((surv >= 0.0) & (surv <= 1.0))

    # Verify hand-computed Breslow baseline at all unique event times.
    uniq_ev = np.unique(t_tr[e_tr == 1])
    h0_ref = np.zeros_like(uniq_ev)
    cum = 0.0
    exp_tr = np.exp(eta_tr)
    for k, tk in enumerate(uniq_ev):
        dk = float(np.sum((t_tr == tk) & (e_tr == 1)))
        rk = float(np.sum(exp_tr[t_tr >= tk]))
        cum += dk / rk
        h0_ref[k] = cum
    np.testing.assert_allclose(tgrid, uniq_ev, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(chf[0], h0_ref * np.exp(eta_te[0]), rtol=1e-10, atol=1e-10)

    # IBS must be sensible and match sksurv if available.
    mask = (tgrid >= t_te.min()) & (tgrid < t_te.max())
    ibs_flc = flc.integrated_brier_score(t_tr, e_tr, t_te, e_te, surv[:, mask], tgrid[mask])
    assert 0.0 < ibs_flc < 0.25
    if HAS_SKSURV:
        y_tr_s = Surv.from_arrays(e_tr.astype(bool), t_tr)
        y_te_s = Surv.from_arrays(e_te.astype(bool), t_te)
        ibs_ref = sksurv_ibs(y_tr_s, y_te_s, surv[:, mask], tgrid[mask])
        assert abs(ibs_flc - ibs_ref) < 1e-12


@pytest.mark.parametrize("device", DEVICES)
def test_permutation_importance_metrics_and_sparse_and_pickle(device):
    """Permutation importance under Harrell/Uno/IBS, sparse CSR/CSC input, sklearn params, pickle."""
    X, time, event = _make_survival_data(n=300, p=8, seed=101)
    X_tr, t_tr, e_tr = X[:200], time[:200], event[:200]
    X_te, t_te, e_te = X[200:], time[200:], event[200:]
    # Keep test times strictly inside train max time for Uno IPCW without tau.
    t_te = np.minimum(t_te, float(np.max(t_tr)) - 1e-3)

    rsf = flc.RandomSurvivalForest(
        n_estimators=30,
        max_depth=5,
        min_samples_leaf=8,
        min_events_leaf=2,
        criterion="c_index",
        device=device,
        random_state=42,
    )
    assert not rsf.__sklearn_is_fitted__()
    params = rsf.get_params()
    assert params["criterion"] == "c_index"
    rsf.set_params(max_depth=6)
    assert rsf.max_depth == 6

    rsf.fit(X_tr, t_tr, e_tr)
    assert rsf.__sklearn_is_fitted__()

    # Sparse CSR and CSC must produce identical predictions to dense.
    p_dense = rsf.predict(X_te)
    p_csr = rsf.predict(sparse.csr_matrix(X_te))
    p_csc = rsf.predict(sparse.csc_matrix(X_te))
    np.testing.assert_allclose(p_dense, p_csr, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(p_dense, p_csc, rtol=0.0, atol=0.0)

    # Fit directly from sparse matrix must match dense fit.
    rsf_sp = flc.RandomSurvivalForest(**rsf.get_params()).fit(sparse.csr_matrix(X_tr), t_tr, e_tr)
    np.testing.assert_allclose(p_dense, rsf_sp.predict(X_te), rtol=0.0, atol=0.0)

    # Permutation importance under all 3 survival metrics: signal features 0..2 > noise 3..7.
    for metric in ("c_index", "uno_c_index", "ibs"):
        res = rsf.permutation_importance(
            X_te,
            t_te,
            e_te,
            metric=metric,
            train_time=t_tr,
            train_event=e_tr,
            n_repeats=4,
            random_state=7,
        )
        imp = res["importances_mean"]
        assert imp.shape == (8,)
        assert np.mean(imp[:3]) > np.mean(imp[3:])
        assert imp[0] > 0.0

    # Pickle round-trip preserves criterion and exact predictions.
    raw = pickle.dumps(rsf)
    rsf2 = pickle.loads(raw)
    assert rsf2.criterion == "c_index"
    np.testing.assert_allclose(p_dense, rsf2.predict(X_te), rtol=0.0, atol=0.0)
