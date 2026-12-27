# coding: utf-8
"""Parity tests for GPU-native RenewTreeOutputBreimanBinary (rf_breiman_leaves=true, #1137)."""

import os

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA-only parity test")


def _assert_leaves_match_breiman_formula(
    booster: flc.Booster,
    X: np.ndarray,
    y: np.ndarray,
    *,
    weights: np.ndarray | None,
    row_mult: np.ndarray | None,
    is_unbalance: bool,
    scale_pos_weight: float,
    sigmoid: float,
    smoothing: float,
) -> None:
    """Assert every leaf of every tree matches the exact analytical Breiman empirical log-odds formula."""
    pos = y > 0.5
    rm_f = np.ones(len(y), dtype=np.float64) if row_mult is None else row_mult.astype(np.float64)
    active = rm_f > 0.0
    w_base = np.ones(len(y), dtype=np.float64) if weights is None else weights.astype(np.float64)
    w_pos = 1.0
    w_neg = 1.0
    if is_unbalance:
        cnt_pos = float(np.sum(active & pos))
        cnt_neg = float(np.sum(active & (~pos)))
        if cnt_pos > 0.0 and cnt_neg > 0.0:
            if cnt_pos > cnt_neg:
                w_neg = cnt_pos / cnt_neg
            else:
                w_pos = cnt_neg / cnt_pos
    w_pos *= scale_pos_weight
    w_eff = np.where(active, w_base * rm_f * np.where(pos, w_pos, w_neg), 0.0)
    w_eff = np.where(w_eff > 0.0, w_eff, 0.0)
    tot_w = float(np.sum(w_eff))
    prior = float(np.sum(w_eff[pos]) / tot_w) if tot_w > 0.0 else 0.5
    safe_prior = float(np.clip(prior, 1e-6, 1.0 - 1e-6))

    leaf_ids = np.asarray(booster.predict(X, pred_leaf=True, device="cpu"))
    if leaf_ids.ndim == 1:
        leaf_ids = leaf_ids[:, None]
    for t in range(booster.num_trees()):
        pred_t = np.asarray(
            booster.predict(X, start_iteration=t, num_iteration=1, raw_score=True, device="cpu"),
            dtype=np.float64,
        )
        for leaf in np.unique(leaf_ids[:, t]):
            mask = leaf_ids[:, t] == leaf
            wy = float(np.sum(w_eff[mask & pos]))
            wt = float(np.sum(w_eff[mask]))
            denom = wt + smoothing
            p_hat = (wy + smoothing * safe_prior) / denom if denom > 0.0 else safe_prior
            p_clamped = float(np.clip(p_hat, 1e-6, 1.0 - 1e-6))
            expected = float(np.log(p_clamped / (1.0 - p_clamped)) / sigmoid)
            np.testing.assert_allclose(pred_t[mask], expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("use_weights", [False, True])
@pytest.mark.parametrize("is_unbalance", [False, True])
@pytest.mark.parametrize("smoothing", [0.0, 3.0])
def test_cuda_breiman_rf_matches_cpu_exact(use_weights: bool, is_unbalance: bool, smoothing: float) -> None:
    """GPU RenewTreeOutputBreimanBinary must match exact analytical log-odds and CPU across weights/imbalance/smoothing."""
    rng = np.random.default_rng(101)
    n, f = 1600, 6
    X = rng.standard_normal((n, f)).astype(np.float32)
    X[:, 0] = np.where(np.arange(n) % 2 == 0, -2.0, 2.0)
    y = ((X[:, 0] + 0.6 * X[:, 1] + 0.3 * rng.standard_normal(n)) > 0.7).astype(np.float32)
    w = None
    if use_weights:
        w = rng.uniform(0.2, 3.0, size=n).astype(np.float32)
        w[::17] = 0.0  # zero-weight rows must be ignored identically

    spw = 1.0 if is_unbalance else 2.2
    sig = 1.4
    base = {
        "objective": "binary",
        "boosting": "rf",
        "rf_breiman_leaves": True,
        "rf_leaf_smoothing": smoothing,
        "is_unbalance": is_unbalance,
        "scale_pos_weight": spw,
        "sigmoid": sig,
        "num_leaves": 8,
        "max_depth": 3,
        "min_data_in_leaf": 10,
        "bagging_fraction": 1.0,
        "bagging_freq": 0,
        "feature_fraction": 0.9,
        "feature_fraction_seed": 13,
        "deterministic": True,
        "quant_mode": "none",
        "seed": 13,
        "verbose": -1,
    }
    boosters = {}
    for dev in ("cpu", "cuda"):
        p = {**base, "device_type": dev}
        if dev == "cuda":
            p["cuda_plan"] = "auto,nonquant_deterministic:on"
        ds = flc.Dataset(X, label=y, weight=w, params=p).construct()
        bst = flc.train(p, ds, num_boost_round=3)
        _assert_leaves_match_breiman_formula(
            bst,
            X,
            y,
            weights=w,
            row_mult=None,
            is_unbalance=is_unbalance,
            scale_pos_weight=spw,
            sigmoid=sig,
            smoothing=smoothing,
        )
        boosters[dev] = bst
    if np.array_equal(
        boosters["cpu"].predict(X, pred_leaf=True, device="cpu"),
        boosters["cuda"].predict(X, pred_leaf=True, device="cpu"),
    ):
        np.testing.assert_allclose(
            boosters["cuda"].predict(X, raw_score=True, device="cpu"),
            boosters["cpu"].predict(X, raw_score=True, device="cpu"),
            rtol=1e-10,
            atol=1e-10,
        )


def test_cuda_breiman_rf_with_row_mult_and_weights() -> None:
    """GPU RenewTreeOutputBreimanBinary honors device row_mult (0/1/2/3) + weights without host sync."""
    # Exact analytical 2-leaf tree with non-trivial row_mult and sample weights.
    X = np.array([[0.0]] * 40 + [[1.0]] * 60, dtype=np.float32)
    y = np.array([1.0] * 10 + [0.0] * 30 + [1.0] * 50 + [0.0] * 10, dtype=np.float32)
    w = np.linspace(0.5, 2.5, 100, dtype=np.float32)
    rm = np.array(([0, 1, 2, 3] * 25), dtype=np.uint8)
    alpha = 2.5
    spw = 1.8
    sig = 1.2

    eff_w = w.astype(np.float64) * rm.astype(np.float64)
    pos_mask = y > 0.5
    sum_pos_all = float(np.sum(eff_w[pos_mask]))
    sum_neg_all = float(np.sum(eff_w[~pos_mask]))
    prior = (spw * sum_pos_all) / (spw * sum_pos_all + sum_neg_all)

    expected = []
    for sl in (slice(0, 40), slice(40, 100)):
        wy = float(np.sum(eff_w[sl][pos_mask[sl]])) * spw
        wn = float(np.sum(eff_w[sl][~pos_mask[sl]]))
        p_hat = (wy + alpha * prior) / (wy + wn + alpha)
        expected.append(np.log(p_hat / (1.0 - p_hat)) / sig)
    expected_arr = np.asarray(expected, dtype=np.float64)
    X_probe = np.array([[0.0], [1.0]], dtype=np.float32)

    for dev in ("cpu", "cuda"):
        params = {
            "objective": "binary",
            "boosting": "rf",
            "device_type": dev,
            "rf_breiman_leaves": True,
            "rf_leaf_smoothing": alpha,
            "scale_pos_weight": spw,
            "sigmoid": sig,
            "num_leaves": 2,
            "max_depth": 1,
            "min_data_in_leaf": 1,
            "bagging_fraction": 1.0,
            "bagging_freq": 0,
            "feature_fraction": 0.9,
            "feature_fraction_seed": 13,
            "verbose": -1,
        }
        ds = flc.Dataset(X, label=y, weight=w, params=params).construct()
        bst = flc.Booster(params=params, train_set=ds)
        bst.set_row_mult(rm)
        bst.update()
        np.testing.assert_allclose(
            bst.predict(X_probe, raw_score=True, device="cpu"), expected_arr, rtol=1e-9, atol=1e-9
        )

        # Also exercise row_mult + per-iteration bagging (effective_cuda_row_mult_)
        params_bag = {**params, "bagging_fraction": 0.75, "bagging_freq": 1, "bagging_seed": 9}
        ds_bag = flc.Dataset(X, label=y, weight=w, params=params_bag).construct()
        bst_bag = flc.Booster(params=params_bag, train_set=ds_bag)
        bst_bag.set_row_mult(rm)
        for _ in range(3):
            bst_bag.update()
        out = bst_bag.predict(X_probe, raw_score=True, device="cpu")
        assert np.all(np.isfinite(out))


@pytest.mark.parametrize("tree_growth", ["leaf_wise", "oblivious"])
def test_cuda_breiman_rf_forest_batched_and_oblivious(tree_growth: str) -> None:
    """Multi-round GPU RF with forest_batched, oblivious growth, and unsplit stumps matches analytical/reference leaves."""
    rng = np.random.default_rng(303)
    n, f = 2000, 8
    X = rng.standard_normal((n, f)).astype(np.float32)
    y = ((1.8 * X[:, 0] - 1.4 * X[:, 1] + 0.4 * rng.standard_normal(n)) > 0.0).astype(np.float32)
    common = {
        "objective": "binary",
        "boosting": "rf",
        "device_type": "cuda",
        "tree_growth": tree_growth,
        "rf_breiman_leaves": True,
        "rf_leaf_smoothing": 1.5,
        "num_leaves": 31,
        "max_depth": 5,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "bagging_seed": 5,
        "feature_fraction_seed": 5,
        "quant_mode": "fixedpoint" if tree_growth == "oblivious" else "none",
        "deterministic": True,
        "verbose": -1,
    }
    p_on = {**common, "cuda_plan": "auto,nonquant_deterministic:on,forest_batched:on"}
    p_off = {**common, "cuda_plan": "auto,nonquant_deterministic:on,forest_batched:off"}
    bst_on = flc.train(p_on, flc.Dataset(X, label=y, params=p_on).construct(), num_boost_round=8)
    bst_off = flc.train(p_off, flc.Dataset(X, label=y, params=p_off).construct(), num_boost_round=8)
    np.testing.assert_allclose(
        bst_on.predict(X, raw_score=True, device="cpu"),
        bst_off.predict(X, raw_score=True, device="cpu"),
        rtol=1e-10,
        atol=1e-10,
    )

    # Full-bag oblivious / leaf-wise exact leaf check + unsplit 1-leaf stump check.
    p_full = {**common, "bagging_fraction": 1.0, "bagging_freq": 0, "cuda_plan": "auto,nonquant_deterministic:on"}
    bst_full = flc.train(p_full, flc.Dataset(X, label=y, params=p_full).construct(), num_boost_round=3)
    _assert_leaves_match_breiman_formula(
        bst_full,
        X,
        y,
        weights=None,
        row_mult=None,
        is_unbalance=False,
        scale_pos_weight=1.0,
        sigmoid=1.0,
        smoothing=1.5,
    )
    p_stump = {**p_full, "min_gain_to_split": 1e9}
    bst_stump = flc.train(p_stump, flc.Dataset(X, label=y, params=p_stump).construct(), num_boost_round=2)
    assert all(tree["num_leaves"] == 1 for tree in bst_stump.dump_model()["tree_info"])
    _assert_leaves_match_breiman_formula(
        bst_stump,
        X,
        y,
        weights=None,
        row_mult=None,
        is_unbalance=False,
        scale_pos_weight=1.0,
        sigmoid=1.0,
        smoothing=1.5,
    )
