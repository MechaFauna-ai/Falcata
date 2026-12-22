# coding: utf-8
"""Unit tests for CPU and CUDA RandomSurvivalForest."""

import os
import pickle
import threading

import numpy as np
import pytest

import falcata as flc

CUDA_ENABLED = os.environ.get("TASK", "") == "cuda"


def _make_survival_data(n: int = 700, p: int = 8, seed: int = 42, add_nans: bool = False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    eta = 1.15 * X[:, 0] - 0.85 * X[:, 1] + 0.6 * np.where(X[:, 0] * X[:, 2] > 0.0, 1.0, -1.0)
    t_ev = (-np.log(rng.uniform(1e-6, 1.0, size=n)) / np.exp(eta)) ** 0.75
    t_ce = -np.log(rng.uniform(1e-6, 1.0, size=n)) / 0.25
    event = (t_ev <= t_ce).astype(np.uint8)
    time = np.minimum(t_ev, t_ce)
    if add_nans:
        X[::15, 0] = np.nan
        X[3::19, 2] = np.nan
    return X, time, event


@pytest.mark.parametrize("criterion", ["logrank", "logrank_score", "breslow"])
def test_rsf_cpu_criteria_curves_and_metrics(criterion: str):
    X_tr, t_tr, e_tr = _make_survival_data(600, 8, seed=10, add_nans=True)
    X_te, t_te, e_te = _make_survival_data(250, 8, seed=20, add_nans=True)

    rsf = flc.RandomSurvivalForest(
        n_estimators=40,
        max_depth=6,
        max_leaves=32,
        min_samples_leaf=8,
        min_events_leaf=2,
        criterion=criterion,
        oob_score=True,
        device="cpu",
        random_state=123,
    )
    rsf.fit(X_tr, t_tr, e_tr, feature_names=[f"feat_{i}" for i in range(8)])

    assert rsf.n_features_in_ == 8
    assert list(rsf.feature_names_in_) == [f"feat_{i}" for i in range(8)]
    assert rsf.oob_score_ is not None
    assert rsf.oob_score_ > 0.68
    assert rsf.oob_risk_ is not None
    assert rsf.oob_risk_.shape == (600,)

    risk = rsf.predict(X_te)
    chf = rsf.predict_cumulative_hazard_function(X_te)
    surv = rsf.predict_survival_function(X_te)
    tg = rsf.time_grid_

    assert risk.shape == (250,)
    assert chf.shape == (250, tg.shape[0])
    assert surv.shape == (250, tg.shape[0])
    assert np.all(np.diff(tg) > 0.0)
    assert np.all(np.diff(chf, axis=1) >= -1e-9)
    assert np.all(np.diff(surv, axis=1) <= 1e-9)
    assert np.all((surv >= 0.0) & (surv <= 1.0))
    np.testing.assert_allclose(risk, chf.sum(axis=1), atol=1e-5)

    c_idx = rsf.score(X_te, t_te, e_te)
    assert c_idx > 0.68
    ibs = flc.integrated_brier_score(t_tr, e_tr, t_te, e_te, surv, tg)
    assert np.isfinite(ibs)
    assert ibs < 0.20


def test_rsf_honest_structured_y_serialization_and_pickle(tmp_path):
    X_tr, t_tr, e_tr = _make_survival_data(500, 6, seed=31)
    X_te, t_te, e_te = _make_survival_data(150, 6, seed=32)

    y_struct = np.zeros(len(t_tr), dtype=[("event", bool), ("time", np.float64)])
    y_struct["event"] = e_tr.astype(bool)
    y_struct["time"] = t_tr

    rsf = flc.RandomSurvivalForest(
        n_estimators=24,
        max_depth=6,
        honest=True,
        honest_fraction=0.5,
        bootstrap=False,
        subsample_fraction=0.8,
        device="cpu",
        random_state=7,
    )
    rsf.fit(X_tr, y_struct, feature_names=[f"c{i}" for i in range(6)])
    r_ref = rsf.predict(X_te)
    s_ref = rsf.predict_survival_function(X_te)

    path = tmp_path / "rsf.flsf"
    rsf.save_model(path)
    loaded = flc.RandomSurvivalForest.load_model(path, device="cpu")
    assert list(loaded.feature_names_in_) == [f"c{i}" for i in range(6)]
    np.testing.assert_allclose(loaded.predict(X_te), r_ref, atol=1e-12)
    np.testing.assert_allclose(loaded.predict_survival_function(X_te), s_ref, atol=1e-12)

    unpickled = pickle.loads(pickle.dumps(rsf))
    np.testing.assert_allclose(unpickled.predict(X_te), r_ref, atol=1e-12)
    assert flc.concordance_index(t_te, e_te, r_ref) > 0.70


def test_rsf_concurrent_predict_during_refit():
    X_tr, t_tr, e_tr = _make_survival_data(300, 6, seed=91)
    X_te, _, _ = _make_survival_data(64, 6, seed=92)
    rsf = flc.RandomSurvivalForest(n_estimators=12, max_depth=4, device="cpu", random_state=5)
    rsf.fit(X_tr, t_tr, e_tr)

    errors = []

    def reader():
        try:
            for _ in range(10):
                out = rsf.predict(X_te)
                assert out.shape == (64,)
                assert np.all(np.isfinite(out))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def writer():
        try:
            for seed in range(5):
                rsf.random_state = seed
                rsf.fit(X_tr, t_tr, e_tr)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=reader)
    t2 = threading.Thread(target=writer)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert not errors


@pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA test only runs when TASK=cuda")
@pytest.mark.parametrize("criterion", ["logrank", "logrank_score", "breslow"])
@pytest.mark.parametrize("honest", [False, True])
def test_rsf_cuda_cpu_parity(criterion: str, honest: bool):
    X_tr, t_tr, e_tr = _make_survival_data(600, 8, seed=401, add_nans=True)
    X_te, t_te, e_te = _make_survival_data(200, 8, seed=402, add_nans=True)

    kwargs = {
        "n_estimators": 20,
        "max_depth": 6,
        "max_leaves": 24,
        "max_time_grid": 64,
        "min_samples_leaf": 8,
        "min_events_leaf": 2,
        "criterion": criterion,
        "honest": honest,
        "oob_score": True,
        "random_state": 88,
    }
    m_cpu = flc.RandomSurvivalForest(device="cpu", **kwargs).fit(X_tr, t_tr, e_tr)
    m_gpu = flc.RandomSurvivalForest(device="cuda", **kwargs).fit(X_tr, t_tr, e_tr)

    np.testing.assert_allclose(m_gpu.predict(X_te), m_cpu.predict(X_te), atol=1e-4)
    np.testing.assert_allclose(
        m_gpu.predict_cumulative_hazard_function(X_te),
        m_cpu.predict_cumulative_hazard_function(X_te),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        m_gpu.predict_survival_function(X_te),
        m_cpu.predict_survival_function(X_te),
        atol=1e-5,
    )
    assert abs(m_gpu.oob_score_ - m_cpu.oob_score_) < 1e-6
    assert m_gpu.score(X_te, t_te, e_te) > 0.68
