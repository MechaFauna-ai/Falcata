"""Tests for Feature 12: Iterative Random Forests (iRF) and Generalized RIT (CPU & CUDA)."""

import os

import numpy as np
import pytest

import falcata as flc

HAS_CUDA = os.environ.get("TASK") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _make_and_dataset(n: int, p: int, order: int, seed: int = 42):
    """Basu et al. (2018) PNAS Boolean AND simulation of specified interaction order."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    # Threshold chosen so positive class has ~20-30% prevalence even at order 5!
    thr = -0.55 if order >= 4 else (-0.25 if order == 3 else 0.0)
    cond = np.ones(n, dtype=bool)
    for j in range(order):
        cond &= X[:, j] > thr
    # Small label noise (3%)
    flip = rng.random(n) < 0.03
    y = np.where(flip, ~cond, cond).astype(np.float32)
    return X, y


def _make_xor_dataset(n: int, p: int, order: int = 2, seed: int = 123):
    """Basu et al. (2018) PNAS Boolean XOR simulation (zero marginal univariate main effects)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    parity = np.zeros(n, dtype=np.int32)
    for j in range(order):
        parity ^= (X[:, j] > 0.0).astype(np.int32)
    flip = rng.random(n) < 0.03
    y = np.where(flip, 1 - parity, parity).astype(np.float32)
    return X, y


@pytest.mark.parametrize("device", DEVICES)
def test_irf_weighted_sampling_and_path_export(device: str) -> None:
    """Zero feature weights strictly block features; exported leaf paths conserve tree sample counts."""
    rng = np.random.default_rng(7)
    n, p = 300, 20
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = ((X[:, 0] > 0.0) & (X[:, 1] > 0.0)).astype(np.float32)

    weights = np.ones(p, dtype=np.float64)
    weights[0] = 0.0
    res = flc.fit_many(
        X,
        y[:, None],
        learner="rf",
        tasks="binary",
        feature_weights=weights,
        n_estimators=40,
        max_depth=5,
        bootstrap=True,
        max_features=0.3,
        device=device,
        keep_models=True,
        seeds=[42],
    )
    try:
        assert res.importances_split[0, 0] == 0.0
        assert res.importances_split[0, 1] > 0.0
        paths = flc.irf.export_decision_paths(res)
        assert paths.n_paths > 40
        assert np.all(paths.leaf_weight > 0)
        assert len(paths.as_list(max_paths=5)) == 5
    finally:
        res.close()


@pytest.mark.skipif(not HAS_CUDA, reason="Requires TASK=cuda")
def test_irf_cpu_vs_cuda_weighted_sampling_exact_parity() -> None:
    """Weighted Efraimidis-Spirakis sampling + path export match tightly between CPU and CUDA."""
    X, y = _make_and_dataset(n=400, p=25, order=3, seed=19)
    weights = np.linspace(0.1, 2.5, 25, dtype=np.float64)
    kw = {
        "learner": "rf",
        "tasks": "binary",
        "feature_weights": weights,
        "n_estimators": 20,
        "max_depth": 5,
        "bootstrap": True,
        "max_features": 5,
        "seeds": [101],
        "keep_models": True,
    }
    rc = flc.fit_many(X, y[:, None], device="cpu", **kw)
    rg = flc.fit_many(X, y[:, None], device="cuda", **kw)
    try:
        np.testing.assert_allclose(rc.importances_gain_raw, rg.importances_gain_raw, rtol=1e-9, atol=1e-9)
        np.testing.assert_array_equal(rc.importances_split, rg.importances_split)
        pc = flc.irf.export_decision_paths(rc)
        pg = flc.irf.export_decision_paths(rg)
        assert pc.n_paths == pg.n_paths
        np.testing.assert_array_equal(pc.features, pg.features)
        np.testing.assert_array_equal(pc.signs, pg.signs)
        np.testing.assert_array_equal(pc.leaf_weight, pg.leaf_weight)
    finally:
        rc.close()
        rg.close()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("order", [2, 3, 4, 5])
def test_irf_planted_and_interactions_orders_2_to_5(device: str, order: int) -> None:
    """Recover planted Boolean AND interactions of orders 2, 3, 4, and 5 with high bootstrap stability."""
    n = 1200 if order >= 4 else 800
    p = 30
    X, y = _make_and_dataset(n=n, p=p, order=order, seed=100 + order)
    # Inject missing values to verify native NaN handling in iRF.
    X[0, 0] = np.nan
    X[5, 2] = np.nan

    res = flc.irf.irf(
        X,
        y,
        task="binary",
        n_iter=4,
        n_estimators=120,
        max_depth=max(6, order + 2),
        min_child_samples=5,
        max_features="sqrt",
        n_bootstrap=20,
        n_rit_trees=300,
        rit_depth=5,
        min_inter_size=2,
        max_inter_size=5,
        device=device,
        seed=42,
    )
    try:
        target = tuple(range(order))
        found_map = {it.features: it for it in res.interactions}
        assert target in found_map, (
            f"Order-{order} AND interaction {target} not recovered on {device}! "
            f"Top found: {[(it.features, round(it.stability, 2)) for it in res.interactions[:10]]}"
        )
        assert found_map[target].stability >= 0.70, (
            f"Order-{order} AND stability too low: {found_map[target].stability:.2f}"
        )
        # Pure noise interaction should have much lower stability than planted interaction.
        noise_stab = max(
            (it.stability for it in res.interactions if all(f >= order for f in it.features)),
            default=0.0,
        )
        assert found_map[target].stability > noise_stab + 0.30
    finally:
        res.close()


@pytest.mark.parametrize("device", DEVICES)
def test_irf_planted_xor_and_signed_interactions(device: str) -> None:
    """Recover pure XOR interaction (zero main effects) and signed AND interaction via estimator API."""
    X_xor, y_xor = _make_xor_dataset(n=1000, p=25, order=2, seed=202)
    est = flc.irf.IterativeRandomForest(
        task="binary",
        n_iter=4,
        n_estimators=150,
        max_depth=6,
        n_bootstrap=20,
        n_rit_trees=300,
        rit_depth=4,
        device=device,
        random_state=42,
    )
    est.fit(X_xor, y_xor)
    try:
        found_xor = {it.features: it for it in est.interactions_}
        assert (0, 1) in found_xor
        assert found_xor[(0, 1)].stability >= 0.75
        preds = est.predict(X_xor[:50])
        proba = est.predict_proba(X_xor[:50])
        assert preds.shape == (50,)
        assert proba.shape == (50, 2)
        assert float(np.mean(preds == y_xor[:50])) > 0.85
    finally:
        assert est.result_ is not None
        est.result_.close()

    # Signed iRF on 3-way AND -> must recover (0+, 1+, 2+)!
    X_and, y_and = _make_and_dataset(n=900, p=25, order=3, seed=303)
    res_s = flc.irf.irf(
        X_and,
        y_and,
        task="binary",
        n_iter=4,
        n_estimators=120,
        max_depth=6,
        n_bootstrap=20,
        n_rit_trees=300,
        rit_depth=5,
        signed=True,
        device=device,
        seed=42,
    )
    try:
        signed_hits = [it for it in res_s.interactions if it.features == (0, 1, 2) and it.signs == (1, 1, 1)]
        assert signed_hits
        assert signed_hits[0].stability >= 0.60
    finally:
        res_s.close()
