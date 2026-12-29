# coding: utf-8
"""Regression tests for #1489 and #1490: linear_tree stability on survival_cox and small-Hessian sampling."""

import numpy as np
import pytest

import falcata as flc

from .utils import BuildInfo

DEVICES = ["cpu", "cuda"] if BuildInfo.has_cuda else ["cpu"]


def _make_cox_data(n: int, seed: int, censor_rate: float = 0.8, scale: float = 1.0, shift: float = 0.0):
    rng = np.random.default_rng(seed)
    X_unit = rng.normal(size=(n, 8))
    t = rng.exponential(size=n) * np.exp(-X_unit[:, 0] - 0.5 * X_unit[:, 1] * X_unit[:, 2])
    censored = rng.random(n) < censor_rate
    y = np.where(censored, -t * rng.random(n), t)
    X = X_unit * scale + shift
    return X, y


def _custom_cox_exact_obj(preds: np.ndarray, train_data: flc.Dataset):
    y = train_data.get_label()
    n = len(y)
    order = np.argsort(np.abs(y), kind="mergesort")
    s_max = float(np.max(preds))
    es = np.exp(np.clip(preds[order] - s_max, -745.0, 0.0))
    risk = np.cumsum(es[::-1])[::-1]
    ev = (y[order] > 0).astype(np.float64)
    h1 = np.cumsum(ev / np.maximum(risk, 1e-300))
    h2 = np.cumsum(ev / np.maximum(risk * risk, 1e-300))
    g = np.empty(n, dtype=np.float64)
    h = np.empty(n, dtype=np.float64)
    g[order] = es * h1 - ev
    h[order] = np.maximum(es * h1 - es * es * h2, 1e-16)
    return g, h


def _concordance_index(y: np.ndarray, scores: np.ndarray) -> float:
    """Harrell's C-index for signed survival labels (>0 event, <0 censored; higher score = higher hazard)."""
    times = np.abs(y)
    events = y > 0
    ev_idx = np.flatnonzero(events)
    concordant = 0.0
    comparable = 0.0
    for i in ev_idx:
        mask = times > times[i]
        if not np.any(mask):
            continue
        diff = scores[i] - scores[mask]
        comparable += float(np.sum(mask))
        concordant += float(np.sum(diff > 0)) + 0.5 * float(np.sum(diff == 0))
    return concordant / comparable if comparable > 0 else float("nan")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", [102, 106, 30, 48])
def test_survival_cox_linear_tree_stable_default_1489(device: str, seed: int):
    X, y = _make_cox_data(n=24000, seed=seed, censor_rate=0.8)
    X_tr, y_tr = X[:20000], y[:20000]
    X_va, y_va = X[20000:], y[20000:]
    ds = flc.Dataset(X_tr, y_tr, params={"linear_tree": True, "device_type": device, "verbosity": -1})
    bst = flc.train(
        {
            "objective": "survival_cox",
            "linear_tree": True,
            "device_type": device,
            "verbosity": -1,
            "num_threads": 3,
        },
        ds,
        num_boost_round=40,
    )
    assert bst.current_iteration() == 40
    raw = bst.predict(X_tr, raw_score=True)
    hazard = bst.predict(X_tr)
    assert np.all(np.isfinite(raw))
    assert np.all(np.isfinite(hazard))
    assert float(np.max(np.abs(raw))) < 30.0
    va_raw = bst.predict(X_va, raw_score=True)
    assert np.all(np.isfinite(va_raw))
    assert _concordance_index(y_va, va_raw) > 0.72


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("scale", "shift"), [(1e-3, 0.0), (1e3, 1e5)])
def test_survival_cox_linear_tree_scale_and_shift_invariant(device: str, scale: float, shift: float):
    X, y = _make_cox_data(n=12000, seed=102, censor_rate=0.8, scale=scale, shift=shift)
    X_tr, y_tr = X[:10000], y[:10000]
    X_va, y_va = X[10000:], y[10000:]
    ds = flc.Dataset(X_tr, y_tr, params={"linear_tree": True, "device_type": device, "verbosity": -1})
    bst = flc.train(
        {
            "objective": "survival_cox",
            "linear_tree": True,
            "device_type": device,
            "verbosity": -1,
            "num_threads": 3,
        },
        ds,
        num_boost_round=40,
    )
    assert bst.current_iteration() == 40
    raw = bst.predict(X_tr, raw_score=True)
    hazard = bst.predict(X_tr)
    assert np.all(np.isfinite(raw))
    assert np.all(np.isfinite(hazard))
    assert float(np.max(np.abs(raw))) < 30.0
    va_raw = bst.predict(X_va, raw_score=True)
    assert np.all(np.isfinite(va_raw))
    assert _concordance_index(y_va, va_raw) > 0.72


def test_survival_cox_default_auto_step_limit_vs_uncapped():
    """Default survival_cox auto-caps steps via AutoStepLimit; max_delta_step=0 restores unbounded Newton."""
    X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    y = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    base = {
        "device_type": "cpu",
        "objective": "survival_cox",
        "num_leaves": 2,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "lambda_l2": 0.0,
        "learning_rate": 1.0,
        "verbose": -1,
    }
    m_auto = flc.train(
        base,
        flc.Dataset(X, y, params={"min_data_in_bin": 1, "verbose": -1}),
        num_boost_round=1,
    )
    m_uncapped = flc.train(
        {**base, "max_delta_step": 0.0},
        flc.Dataset(X, y, params={"min_data_in_bin": 1, "verbose": -1}),
        num_boost_round=1,
    )
    np.testing.assert_allclose(np.log(m_auto.predict(X))[0], 1.0, rtol=1e-5, atol=1e-5)
    # With round-once count estimation, splitting row 0 alone (h=3/16 vs mean 23/48) estimates 0 rows
    # on the left (< min_data_in_leaf=1), so the tree splits {0,1} vs {2,3} with exact Newton step 84/43.
    np.testing.assert_allclose(np.log(m_uncapped.predict(X))[0], 84.0 / 43.0, rtol=1e-5, atol=1e-5)


def test_survival_cox_linear_split_gain_stable():
    X, y = _make_cox_data(n=12000, seed=102, censor_rate=0.8)
    ds = flc.Dataset(X, y, params={"linear_tree": True, "device_type": "cpu", "verbosity": -1})
    bst = flc.train(
        {
            "objective": "survival_cox",
            "linear_tree": True,
            "linear_split_gain": True,
            "device_type": "cpu",
            "verbosity": -1,
            "num_threads": 3,
        },
        ds,
        num_boost_round=25,
    )
    assert bst.current_iteration() == 25
    raw = bst.predict(X, raw_score=True)
    assert np.all(np.isfinite(raw))
    assert float(np.max(np.abs(raw))) < 30.0


@pytest.mark.parametrize("linear_tree", [False, True])
def test_survival_cox_heavy_censoring_95pct_stable(linear_tree: bool):
    for seed in (102, 106, 4):
        X, y = _make_cox_data(n=16000, seed=seed, censor_rate=0.95)
        ds = flc.Dataset(X, y, params={"linear_tree": linear_tree, "device_type": "cpu", "verbosity": -1})
        bst = flc.train(
            {
                "objective": "survival_cox",
                "linear_tree": linear_tree,
                "device_type": "cpu",
                "verbosity": -1,
                "num_threads": 3,
            },
            ds,
            num_boost_round=40,
        )
        assert bst.current_iteration() == 40
        raw = bst.predict(X, raw_score=True)
        hazard = bst.predict(X)
        assert np.all(np.isfinite(raw))
        assert np.all(np.isfinite(hazard))
        assert float(np.max(np.abs(raw))) < 30.0


def test_survival_cox_custom_objective_linear_tree_stable():
    # Custom objective has max_delta_step=0 (no AutoStepLimit): stabilization relies purely on
    # the centered Schur unit-Hessian prior in LinearLeafSolver.
    for seed in (102, 106):
        X, y = _make_cox_data(n=24000, seed=seed, censor_rate=0.8)
        ds = flc.Dataset(X, y, params={"linear_tree": True, "device_type": "cpu", "verbosity": -1})
        bst = flc.train(
            {
                "objective": _custom_cox_exact_obj,
                "linear_tree": True,
                "device_type": "cpu",
                "verbosity": -1,
                "num_threads": 3,
            },
            ds,
            num_boost_round=40,
        )
        assert bst.current_iteration() == 40
        raw = bst.predict(X, raw_score=True)
        assert np.all(np.isfinite(raw))
        assert float(np.max(np.abs(raw))) < 30.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("objective", "rare_q", "nan_frac", "sampling"),
    [
        ("binary", 0.99, 0.0, {"bagging_fraction": 0.3, "bagging_freq": 1}),
        ("binary", 0.998, 0.0, {"bagging_fraction": 0.3, "bagging_freq": 1}),
        ("binary", 0.99, 0.0, {"bagging_fraction": 0.3, "bagging_freq": 1, "use_quantized_grad": True}),
        ("binary", 0.99, 0.2, {"bagging_fraction": 0.3, "bagging_freq": 1, "max_delta_step": 0.0}),
        ("cross_entropy", 0.99, 0.2, {"bagging_fraction": 0.3, "bagging_freq": 1}),
        ("ordinal_cdf", None, 0.0, {"data_sample_strategy": "goss"}),
        ("ordinal_cdf", None, 0.0, {"bagging_fraction": 0.3, "bagging_freq": 1}),
    ],
)
def test_linear_tree_small_hessian_sampling_stable_1490(
    device: str, objective: str, rare_q, nan_frac: float, sampling: dict
):
    n = 6000
    for seed in range(5):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n, 5))
        f = X[:, 0] + 0.7 * X[:, 1] * X[:, 2] + 0.5 * rng.normal(size=n)
        y = (f > np.quantile(f, rare_q)).astype(float) if rare_q is not None else f
        if nan_frac > 0.0:
            X[rng.random(X.shape) < nan_frac] = np.nan
        ds = flc.Dataset(X, y, params={"linear_tree": True, "device_type": device, "verbosity": -1})
        params = {
            "objective": objective,
            "linear_tree": True,
            "device_type": device,
            "verbosity": -1,
            "num_threads": 3,
            **sampling,
        }
        bst = flc.train(params, ds, num_boost_round=50)
        raw = bst.predict(X, raw_score=True)
        assert np.all(np.isfinite(raw))
        assert float(np.max(np.abs(raw))) < 40.0, (
            f"device={device} obj={objective} seed={seed} max|raw|={np.max(np.abs(raw))}"
        )


@pytest.mark.parametrize("device", DEVICES)
def test_weighted_l2_linear_tree_matches_unweighted(device: str):
    """Uniform sample weights on L2 regression must preserve exact unperturbed linear ridge fits."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(400, 4))
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5 * X[:, 2] * X[:, 3]
    common = {
        "objective": "regression",
        "linear_tree": True,
        "linear_lambda": 0.0,
        "deterministic": True,
        "quant_mode": "none",
        "device_type": device,
        "num_leaves": 7,
        "num_threads": 2,
        "verbosity": -1,
    }
    m_unw = flc.train(
        common,
        flc.Dataset(X, y, params={"linear_tree": True, "device_type": device, "verbosity": -1}),
        num_boost_round=10,
    )
    m_w1 = flc.train(
        common,
        flc.Dataset(X, y, weight=np.ones(len(y)), params={"linear_tree": True, "device_type": device, "verbosity": -1}),
        num_boost_round=10,
    )
    m_w2 = flc.train(
        common,
        flc.Dataset(
            X, y, weight=np.full(len(y), 2.0), params={"linear_tree": True, "device_type": device, "verbosity": -1}
        ),
        num_boost_round=10,
    )
    p_unw = m_unw.predict(X)
    np.testing.assert_allclose(m_w1.predict(X), p_unw, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(m_w2.predict(X), p_unw, rtol=1e-6, atol=1e-6)


def test_linear_tree_edge_cases_shrinkage_refit_and_single_bin():
    # 1. Huge feature offset + tiny slope pruned by Tree::Shrinkage must not leave uncompensated LeafConst.
    X_big = ((15000.0 + np.linspace(-1.0, 1.0, 200)) * 1e34)[:, None]
    y_cox = np.linspace(1.0, 200.0, 200)
    ds_big = flc.Dataset(X_big, y_cox, params={"linear_tree": True, "verbosity": -1})
    m_big = flc.train(
        {"objective": "survival_cox", "linear_tree": True, "verbosity": -1, "num_threads": 2},
        ds_big,
        num_boost_round=4,
    )
    assert np.all(np.isfinite(m_big.predict(X_big, raw_score=True)))
    assert np.all(np.isfinite(m_big.predict(X_big)))
    assert float(np.max(np.abs(m_big.predict(X_big, raw_score=True)))) < 30.0

    # 2. Zero-weight leaf on binary refit must apply decay_rate exactly once (not twice).
    X_r = np.arange(10.0)[:, None]
    y_r = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    p_r = {
        "linear_tree": True,
        "objective": "binary",
        "learning_rate": 1.0,
        "num_leaves": 2,
        "min_data_in_bin": 1,
        "min_data_in_leaf": 5,
        "device_type": "cpu",
        "verbosity": -1,
    }
    b_r = flc.train(
        p_r,
        flc.Dataset(X_r, y_r, params={"linear_tree": True, "min_data_in_bin": 1, "verbosity": -1}),
        num_boost_round=1,
    )
    m_r = b_r.refit(X_r, y_r, decay_rate=0.5, weight=np.r_[np.zeros(5), np.ones(5)])
    np.testing.assert_allclose(
        m_r.predict(X_r, raw_score=True)[:5], b_r.predict(X_r, raw_score=True)[:5] * 0.5, rtol=1e-12, atol=1e-12
    )

    # 3. Single numerical bin + NaN bin (max_bin=2) uses observed [vmin, vmax] for scale invariance.
    rng = np.random.default_rng(19)
    x_fin = np.linspace(1.0, 3.0, 100)
    x_base = np.concatenate([x_fin, np.full(100, np.nan)])[:, None]
    y_bin = np.concatenate([(x_fin > 2.0).astype(float), rng.integers(0, 2, size=100).astype(float)])
    spreads = []
    for scale in (1.0, 1e-4):
        Xs = x_base * scale
        ds_s = flc.Dataset(Xs, y_bin, params={"linear_tree": True, "max_bin": 2, "min_data_in_bin": 1, "verbosity": -1})
        ms = flc.train(
            {
                "objective": "binary",
                "linear_tree": True,
                "max_bin": 2,
                "num_leaves": 2,
                "min_data_in_leaf": 10,
                "verbosity": -1,
                "num_threads": 2,
            },
            ds_s,
            num_boost_round=5,
        )
        preds = ms.predict(Xs[:100], raw_score=True)
        spreads.append(float(np.ptp(preds)))
    np.testing.assert_allclose(spreads[1], spreads[0], rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not BuildInfo.has_cuda, reason="CUDA parity test requires CUDA build")
def test_linear_tree_stabilized_cpu_cuda_parity():
    rng = np.random.default_rng(11)
    n = 2000
    X = rng.normal(size=(n, 5)) * 100.0 + 500.0
    f = (X[:, 0] - 500.0) / 100.0 + 0.7 * ((X[:, 1] - 500.0) / 100.0) * ((X[:, 2] - 500.0) / 100.0)
    y = (f > np.quantile(f, 0.95)).astype(float)
    # Include both NaN and +inf to verify CUDA excludes all non-finite rows identically to CPU.
    X[10, 0] = np.nan
    X[25, 1] = np.inf
    X[40, 2] = -np.inf
    common = {
        "objective": "binary",
        "linear_tree": True,
        "deterministic": True,
        "quant_mode": "none",
        "num_leaves": 15,
        "num_threads": 2,
        "verbosity": -1,
    }
    bst_cpu = flc.train(
        {**common, "device_type": "cpu"},
        flc.Dataset(X, y, params={"linear_tree": True, "device_type": "cpu", "verbosity": -1}),
        num_boost_round=15,
    )
    bst_cuda = flc.train(
        {**common, "device_type": "cuda"},
        flc.Dataset(X, y, params={"linear_tree": True, "device_type": "cuda", "verbosity": -1}),
        num_boost_round=15,
    )
    p_cpu = bst_cpu.predict(X, raw_score=True)
    p_cuda = bst_cuda.predict(X, raw_score=True)
    assert np.all(np.isfinite(p_cpu))
    assert np.all(np.isfinite(p_cuda))
    np.testing.assert_allclose(p_cuda, p_cpu, rtol=1e-4, atol=1e-4)
