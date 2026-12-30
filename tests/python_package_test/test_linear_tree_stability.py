# coding: utf-8
"""Regression tests for #1489 and #1490: linear_tree stability on survival_cox and small-Hessian sampling."""

import ctypes

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _LIB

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
    # the other half is the starting score of the refit data: one positive among the five weighted rows
    np.testing.assert_allclose(
        m_r.predict(X_r, raw_score=True)[:5],
        b_r.predict(X_r, raw_score=True)[:5] * 0.5 + 0.5 * np.log(0.2 / 0.8),
        rtol=1e-12,
        atol=1e-12,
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


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("quantized", [False, True])
def test_weighted_linear_leaves_with_too_few_rows_stay_constant_1548(device: str, quantized: bool):
    """With row weights the split search estimates row counts, so a leaf can hold fewer than min_data_in_leaf rows."""
    for seed in (10, 11, 12, 13, 14, 15):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(5000, 6)).astype(np.float32)
        y = X[:, 0] * 2 + X[:, 1] * X[:, 2] + 0.2 * rng.normal(size=5000)
        w = rng.poisson(1, 5000)
        X, y, w = X[w > 0], y[w > 0], w[w > 0].astype(np.float32)
        params = {
            "objective": "regression",
            "linear_tree": True,
            "use_quantized_grad": quantized,
            "device_type": device,
            "num_leaves": 13,
            "learning_rate": 0.15,
            "num_threads": 2,
            "verbosity": -1,
        }
        bst = flc.train(params, flc.Dataset(X, y, weight=w, params=params), num_boost_round=16)
        assert np.mean((bst.predict(X) - y) ** 2) < 2.0
        leaves = bst.predict(X, pred_leaf=True)
        for index, tree in enumerate(bst.dump_model()["tree_info"]):
            rows = np.bincount(leaves[:, index], minlength=tree["num_leaves"])
            stack = [tree["tree_structure"]]
            while stack:
                node = stack.pop()
                if "leaf_index" in node:
                    assert rows[node["leaf_index"]] >= 20 or not node["leaf_coeff"]
                else:
                    stack += [node["left_child"], node["right_child"]]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("decay_rate", [0.0, 0.5])
def test_refit_with_missing_values_shrinks_constant_leaves_once(device: str, decay_rate: float):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(3000, 3))
    X[:, 2] = rng.integers(0, 4, 3000)
    X[::100, 0] = np.nan
    y = 5.0 * (X[:, 2] % 2) + rng.normal(size=3000) * 0.1
    params = {
        "objective": "regression",
        "linear_tree": True,
        "num_leaves": 4,
        "learning_rate": 0.1,
        "device_type": device,
        "categorical_feature": [2],
        "verbosity": -1,
    }
    bst = flc.train(params, flc.Dataset(X, y, params=params, categorical_feature=[2]), num_boost_round=4)
    refitted = bst.refit(X, y, decay_rate=decay_rate)
    checked = 0
    for tree in refitted.dump_model()["tree_info"][1:]:
        stack = [tree["tree_structure"]]
        while stack:
            node = stack.pop()
            if "leaf_index" in node:
                if not node["leaf_coeff"]:
                    checked += 1
                    assert node["leaf_const"] == pytest.approx(node["leaf_value"], rel=1e-6)
            elif "split_feature" in node:
                stack += [node["left_child"], node["right_child"]]
    assert checked > 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("split_gain", [False, True])
@pytest.mark.parametrize("decay_rate", [0.0, 0.5, 0.9])
def test_refit_on_the_training_data_reproduces_the_model(device: str, split_gain: bool, decay_rate: float):
    """The first tree holds the average of the labels: refit starts from it, as for plain trees."""
    if split_gain and device != "cpu":
        pytest.skip("linear_split_gain is CPU only")
    rng = np.random.default_rng(5)
    X = rng.normal(size=(2000, 3))
    y = 100.0 + 3.0 * X[:, 0] + X[:, 1] ** 2 + rng.normal(size=2000) * 0.1
    params = {
        "objective": "regression",
        "linear_tree": True,
        "linear_split_gain": split_gain,
        "num_leaves": 7,
        "device_type": device,
        "verbosity": -1,
    }
    bst = flc.train(params, flc.Dataset(X, y, params=params), num_boost_round=10)
    np.testing.assert_allclose(bst.refit(X, y, decay_rate=decay_rate).predict(X), bst.predict(X), atol=2e-2)


def _steps(device: str, linear: bool, **params):
    base = {"objective": "regression", "num_leaves": 2, "learning_rate": 0.1, "verbosity": -1, "device_type": device}
    return {**base, "linear_tree": linear, **params}


_STEP_X = np.repeat([0.0, 1.0], 32)[:, None]
_STEP_Y = 100.0 + 16.0 * _STEP_X[:, 0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("linear", [False, True])
def test_refit_keeps_the_start_of_the_training(device: str, linear: bool):
    def train(params, y=_STEP_Y, rounds=1):
        return flc.train(params, flc.Dataset(_STEP_X, y, params=params, free_raw_data=False), rounds)

    grid = np.array([[0.0], [1.0]])
    # no usable feature in the refit data: still no average for a model that was trained without it
    bst = train(_steps(device, linear, boost_from_average=False))
    np.testing.assert_allclose(
        bst.refit(_STEP_X[::2], _STEP_Y[::2], decay_rate=0.0).predict(grid), [10.0, 11.6], rtol=1e-5
    )
    # a given init_score replaces the average, not the learning rate
    refitted = train(_steps(device, linear)).refit(
        _STEP_X, _STEP_Y - 108.0, decay_rate=0.0, init_score=np.zeros(len(_STEP_X))
    )
    np.testing.assert_allclose(refitted.predict(grid), [-0.8, 0.8], rtol=1e-5)
    # merged DART members: the average flag, and the learning rate of the first round
    for params in (
        _steps(device, linear, boosting="dart", learning_rate=1.0, boost_from_average=False),
        _steps(device, linear, boosting="dart", learning_rate=0.2, drop_rate=0.4, skip_drop=0.0, drop_seed=7),
    ):
        bst = train(params, rounds=3)
        merged = flc.merge_boosters([bst], weights=[1.0])
        np.testing.assert_allclose(
            merged.refit(_STEP_X, _STEP_Y, decay_rate=0.0).predict(grid),
            bst.refit(_STEP_X, _STEP_Y, decay_rate=0.0).predict(grid),
            rtol=1e-5,
        )


@pytest.mark.parametrize("device", DEVICES)
def test_refit_of_linear_trees_keeps_constant_leaves(device: str):
    # an empty leaf keeps its intercept, which differs from the regularized leaf output
    params = _steps(device, True, lambda_l2=32.0, learning_rate=0.5)
    train_set = flc.Dataset(_STEP_X, _STEP_Y, params=params, free_raw_data=False)
    bst = flc.train(params, train_set, 2)
    refitted = bst.refit(_STEP_X[32:], _STEP_Y[32:], decay_rate=1.0, reference=train_set)
    np.testing.assert_allclose(refitted.predict(_STEP_X), bst.predict(_STEP_X), rtol=1e-6)
    # a leaf that min_data_in_leaf kept constant keeps the regularized output
    x = np.repeat([0.0, 1.0, 2.0, 3.0], [8, 8, 32, 32])
    weight = np.where(x < 2, 4.0, 1.0)
    params = _steps(device, True, lambda_l2=64.0)
    bst = flc.train(params, flc.Dataset(x[:, None], 10 * x, weight=weight, params=params), 2)
    refitted = bst.refit(x[:, None], 10 * x, decay_rate=0.0, weight=weight)
    np.testing.assert_allclose(refitted.predict(x[:, None]), bst.predict(x[:, None]), rtol=1e-5)


@pytest.mark.parametrize("decay_rate", [0.0, 0.5, 1.0])
def test_refit_of_a_linear_first_tree_keeps_its_intercept(decay_rate: float):
    params = _steps("cpu", True, linear_split_gain=True, lambda_l2=32.0, learning_rate=0.5)
    bst = flc.train(params, flc.Dataset(_STEP_X, _STEP_Y, params=params), 1)
    refitted = bst.refit(_STEP_X, _STEP_Y, decay_rate=decay_rate)
    np.testing.assert_allclose(refitted.predict(_STEP_X), bst.predict(_STEP_X), rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_linear_forest_of_constant_labels(device: str):
    params = _steps(device, True, boosting="rf", boost_from_average=False, bagging_fraction=0.1, bagging_freq=1)
    bst = flc.train(params, flc.Dataset(np.arange(100.0)[:, None], np.full(100, 10.0), params=params), 3)
    np.testing.assert_allclose(bst.predict(np.arange(100.0)[:, None]), 10.0, rtol=1e-5)


def _two_values(low, high):
    return np.repeat([[0.0], [1.0]], 32, axis=0), np.repeat([low, high], 32)


def _step_params(device: str, **kwargs):
    return {"num_leaves": 2, "learning_rate": 0.1, "device_type": device, "verbosity": -1, **kwargs}


def _refit_in_place(booster: flc.Booster, X: np.ndarray) -> flc.Booster:
    leaves = np.ascontiguousarray(booster.predict(X, pred_leaf=True), dtype=np.int32).reshape(len(X), -1)
    ptr = leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    assert _LIB.FLC_BoosterRefit(booster._handle, ptr, *(ctypes.c_int32(size) for size in leaves.shape)) == 0
    return booster


@pytest.mark.parametrize("device", DEVICES)
def test_refit_does_not_fit_slopes_to_a_few_rows(device: str):
    """Two rows 2e-6 apart gave a slope of 9e5."""
    x = np.repeat([-2.0, -1.0, 1.0, 2.0], 32)
    params = _step_params(device, linear_tree=True, learning_rate=0.9)
    model = flc.train(params, flc.Dataset(x[:, None], np.repeat([-5.0, 0.0, 10.0, 15.0], 32), params=params), 2)
    x = np.r_[-1e-6, 1e-6, np.repeat([1.75, 2.0], 32)]
    pred = model.refit(x[:, None], np.where(x > 0, 10.0, -10.0), decay_rate=0.0).predict([[-2.0], [2.0]])
    assert np.all(np.abs(pred) < 20.0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("linear", [True, False])
def test_refit_without_weight_keeps_the_decayed_model(device: str, linear: bool):
    """The weighted average of the labels is 0 / 0."""
    X, y = _two_values(100.0, 116.0)
    params = _step_params(device, linear_tree=linear)
    model = flc.train(params, flc.Dataset(X, y, params=params), 1)
    refitted = model.refit(X, y, weight=np.zeros(len(y)), decay_rate=1.0)
    np.testing.assert_allclose(refitted.predict(X), model.predict(X), rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("linear", [True, False])
def test_refit_of_an_unsplit_first_tree_without_average(device: str, linear: bool):
    """Training sets such a tree to the average, but only after the gradients of the round."""
    X, _ = _two_values(0.0, 0.0)
    params = _step_params(device, linear_tree=linear, boost_from_average=False)
    constant = {**params, "lambda_l2": 32.0}
    y = np.full(64, 12.0)
    model = flc.train(constant, flc.Dataset(X, y, params=constant), 1)
    np.testing.assert_allclose(model.refit(X, y, decay_rate=0.0).predict(X), 12.0, rtol=1e-6)

    params.update(objective="multiclass", num_class=3)
    X = np.repeat([[0.0], [0.0], [1.0], [1.0]], 32, axis=0)
    y = np.repeat([0, 1, 2, 1], 32)  # no split for class 1
    model = flc.train(params, flc.Dataset(X, y, params=params), 1)
    # a quarter of the rows is too few for any split: the refit data has no usable feature
    refitted = model.refit(X[::4], y[::4], decay_rate=0.0)
    np.testing.assert_allclose(refitted.predict(X, raw_score=True), model.predict(X, raw_score=True), atol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_refit_solves_an_intercept_that_equals_the_output_by_chance(device: str):
    """Both are 0 in the middle leaf, whose refit then regularized the intercept."""
    X = np.repeat([[0.0], [1.0], [2.0]], 32, axis=0)
    y = np.repeat([-10.0, 0.0, 10.0], 32)
    params = _step_params(
        device,
        linear_tree=True,
        linear_split_gain=True,
        num_leaves=3,
        lambda_l2=32.0,
        learning_rate=0.5,
        boost_from_average=False,
    )

    def fit(label):
        return flc.train(params, flc.Dataset(X, label, params=params, categorical_feature=[0]), 1)

    pred = fit(y).refit(X, y - 1.0, decay_rate=0.0).predict(X)
    np.testing.assert_allclose(pred, fit(y - 1.0).predict(X), atol=1e-2)


def test_refit_of_float_leaves_keeps_constant_leaves():
    X, y = _two_values(100.0, 116.0)
    params = _step_params("cpu", linear_tree=True, lambda_l2=32.0)
    model = flc.train(params, flc.Dataset(X, y, params=params), 1)
    loaded = flc.Booster(model_str=model.model_to_string()).model_from_binary(model.model_to_binary(f32_leaves=True))
    refitted = loaded.refit(X, y, decay_rate=0.0)
    np.testing.assert_allclose(refitted.predict(X), model.refit(X, y, decay_rate=0.0).predict(X), rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("linear", [True, False])
def test_refit_in_place_starts_as_training(device: str, linear: bool):
    X, y = _two_values(100.0, 116.0)
    params = _step_params(device, linear_tree=linear, refit_decay_rate=0.0)
    # DART lowered the learning rate of its last iteration, not that of its first
    dart = {**params, "boosting": "dart", "learning_rate": 0.2, "drop_rate": 0.4, "skip_drop": 0.0, "drop_seed": 7}
    booster = flc.Booster(dart, flc.Dataset(X, y, params=dart, free_raw_data=False))
    for _ in range(3):
        booster.update()
    pred = _refit_in_place(booster, X).predict([[0.0], [1.0]], num_iteration=1)
    np.testing.assert_allclose(pred, [106.4, 109.6], atol=1e-3)

    # an exposure is an offset: the average is on top of it
    X, y = _two_values(2.0, 3.0)
    params["objective"] = "poisson"
    booster = flc.Booster(params, flc.Dataset(X, y, exposure=np.ones(64), params=params, free_raw_data=False))
    booster.update()
    before = booster.predict(X, raw_score=True)
    np.testing.assert_allclose(_refit_in_place(booster, X).predict(X, raw_score=True), before, atol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_refit_keeps_the_learning_rate_of_the_first_tree_without_average(device: str):
    """A learning rate of 1 looks like the shrinkage of a tree that holds the average."""
    X, y = _two_values(2.0, 20.0)
    params = _step_params(device, boost_from_average=False, lambda_l2=32.0)
    schedule = flc.reset_parameter(learning_rate=[1.0, 0.1])
    model = flc.train(params, flc.Dataset(X, y, params=params), 2, callbacks=[schedule])
    np.testing.assert_allclose(model.refit(X, y, decay_rate=0.0).predict(X), model.predict(X), rtol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_refit_solves_the_intercept_of_a_leaf_that_was_zero(device: str):
    X = np.repeat([[0.0], [1.0], [2.0]], 32, axis=0)
    params = _step_params(
        device, linear_tree=True, linear_split_gain=True, learning_rate=0.5, lambda_l2=32.0, boost_from_average=False
    )

    def fit(*label):
        return flc.train(params, flc.Dataset(X, np.repeat(label, 32), params=params), 1)

    refitted = fit(0.0, 10.0, 12.0).refit(X, np.repeat([-2.0, 10.0, 12.0], 32), decay_rate=0.0)
    np.testing.assert_allclose(refitted.predict(X[:32]), fit(-2.0, 10.0, 12.0).predict(X[:32]), atol=1e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_second_refit_keeps_the_l1_penalty_of_leaves_without_slopes(device: str):
    """The first refit sets both leaves to 0, so they no longer show that training kept the constant output."""
    X, y = _two_values(-2.0, 2.0)
    params = _step_params(device, linear_tree=True, learning_rate=0.5, lambda_l1=32.0, boost_from_average=False)
    model = flc.train(params, flc.Dataset(X, y, params=params), 1)
    np.testing.assert_allclose(model.predict(X), np.sign(y) * 0.5, rtol=1e-3)
    once = model.refit(X, y / 4, decay_rate=0.0)
    np.testing.assert_allclose(once.predict(X), 0.0, atol=1e-6)
    np.testing.assert_allclose(once.refit(X, y / 4, decay_rate=0.5).predict(X), 0.0, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_refit_solves_the_intercept_of_a_leaf_that_was_zero_with_l1(device: str):
    """The gradients of the leaf cancelled; the other leaf of the tree has a slope."""
    X = np.repeat([[0.0], [1.0], [2.0]], 32, axis=0)
    params = _step_params(device, linear_tree=True, lambda_l1=32.0, learning_rate=0.5, boost_from_average=False)

    def fit(*label):
        return flc.train(params, flc.Dataset(X, np.repeat(label, 32), params=params), 2)

    refitted = fit(0.0, 10.0, 12.0).refit(X, np.repeat([-0.5, 10.0, 12.0], 32), decay_rate=0.0)
    np.testing.assert_allclose(refitted.predict(X), fit(-0.5, 10.0, 12.0).predict(X), atol=1e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_refit_of_merged_models_keeps_slopes_of_small_leaves(device: str):
    """The merged model has the min_data_in_leaf of its first member, 32; the leaf of the second has 16 rows."""
    counts = [8, 8, 32, 32]
    X = np.repeat([[-2.0], [-1.0], [1.0], [2.0]], counts, axis=0)
    y = np.repeat([-8.0, -4.0, 10.0, 12.0], counts)
    members = []
    for min_data_in_leaf in (32, 4):
        params = _step_params(
            device,
            linear_tree=True,
            linear_split_gain=True,
            learning_rate=0.5,
            boost_from_average=False,
            min_data_in_leaf=min_data_in_leaf,
        )
        members.append(flc.train(params, flc.Dataset(X, y, params=params), 1))
    merged = flc.merge_boosters(members, weights=[0.0, 1.0]).refit(X, y, decay_rate=0.0)
    np.testing.assert_allclose(merged.predict(X), members[1].refit(X, y, decay_rate=0.0).predict(X), atol=1e-3)
