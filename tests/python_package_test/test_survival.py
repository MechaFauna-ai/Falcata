# coding: utf-8
"""Always-on CPU unit & regression tests for survival_aft, survival_cox, and survival metrics."""

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

import falcata as flc


def _aft_nll_single(dist: str, sigma: float, y_lo: float, y_hi: float, score: float) -> float:
    """Evaluate exact AFTNLLMetric for a single observation via Booster(init_score=score)."""
    X = np.array([[0.0]], dtype=np.float32)
    ds = flc.Dataset(
        X,
        np.array([y_lo], dtype=np.float32),
        label_upper_bound=np.array([y_hi], dtype=np.float32),
        init_score=np.array([score], dtype=np.float64),
        params={"verbose": -1},
    )
    bst = flc.Booster(
        {
            "device_type": "cpu",
            "objective": "survival_aft",
            "aft_loss_distribution": dist,
            "aft_loss_distribution_scale": sigma,
            "metric": "aft_nll",
            "boost_from_average": False,
            "verbose": -1,
        },
        ds,
    )
    return float(bst.eval_train()[0][2])


def _aft_one_step_leaf(dist: str, sigma: float, y_lo: float, y_hi: float, score: float, ref_hess: float = 1.0) -> float:
    """Extract -g / h for row 0 from a 2-row split where row 1 has zero gradient and matched Hessian."""
    X = np.array([[0.0], [1.0]], dtype=np.float32)
    h_unit = (0.5 if dist == "logistic" else 1.0) / (sigma * sigma)
    w_ref = max(1e-12, float(ref_hess) / h_unit)
    ds = flc.Dataset(
        X,
        np.array([y_lo, 1.0], dtype=np.float32),
        weight=np.array([1.0, w_ref], dtype=np.float32),
        label_upper_bound=np.array([y_hi, 1.0], dtype=np.float32),
        init_score=np.array([score, 0.0], dtype=np.float64),
        params={"min_data_in_bin": 1, "min_data_in_leaf": 1, "feature_pre_filter": False, "verbose": -1},
    )
    bst = flc.Booster(
        {
            "device_type": "cpu",
            "objective": "survival_aft",
            "aft_loss_distribution": dist,
            "aft_loss_distribution_scale": sigma,
            "boost_from_average": False,
            "num_leaves": 2,
            "min_data_in_leaf": 1,
            "min_sum_hessian_in_leaf": 0.0,
            "min_gain_to_split": 0.0,
            "lambda_l2": 0.0,
            "learning_rate": 1.0,
            "verbose": -1,
        },
        ds,
    )
    bst.update()
    return float(bst.predict(X, raw_score=True)[0])


@pytest.mark.parametrize("dist", ["normal", "logistic", "extreme"])
@pytest.mark.parametrize(
    ("case_name", "y_lo", "y_hi", "score"),
    [
        ("uncensored", 3.5, 3.5, 0.8),
        ("right_censored", 2.0, float("inf"), 0.5),
        ("left_censored", 0.0, 4.0, 1.5),
        ("interval_wide", 1.5, 4.5, 0.9),
        ("interval_narrow_pos", 1.0, float(np.nextafter(np.float32(1.0), np.float32(np.inf))), -2.0),
        ("interval_right_tail", 1.0, 2.0, -5.0),
        ("interval_left_tail", 1.0, 2.0, 5.0),
    ],
)
def test_aft_derivatives_match_finite_differences(dist, case_name, y_lo, y_hi, score):
    """Verify AFT Newton step (-g / h) matches central finite differences of aft_nll."""
    sigma = 1.3
    eps = 1e-4
    l0 = _aft_nll_single(dist, sigma, y_lo, y_hi, score)
    lp = _aft_nll_single(dist, sigma, y_lo, y_hi, score + eps)
    lm = _aft_nll_single(dist, sigma, y_lo, y_hi, score - eps)
    assert math.isfinite(l0)
    fd_g = (lp - lm) / (2.0 * eps)
    fd_h = (lp - 2.0 * l0 + lm) / (eps * eps)
    # Only compare when gradient and Hessian are strictly inside the [-15, 15] / [1e-16, 15] caps
    if abs(fd_g) < 14.0 and 1e-5 < fd_h < 14.0:
        expected_step = -fd_g / fd_h
        actual_step = _aft_one_step_leaf(dist, sigma, y_lo, y_hi, score, ref_hess=fd_h)
        np.testing.assert_allclose(actual_step, expected_step, rtol=1e-2, atol=1e-2)


def test_aft_extreme_upper_tail_nll_is_monotone_and_normal_continuous():
    """Regression: Extreme NLL must strictly increase for z > 20; Normal NLL continuous at z = 25."""
    losses_unc = [_aft_nll_single("extreme", 1.0, 1.0, 1.0, -float(z)) for z in (20, 21, 30, 100)]
    losses_rc = [_aft_nll_single("extreme", 1.0, 1.0, float("inf"), -float(z)) for z in (20, 21, 30, 100)]
    assert all(math.isfinite(v) for v in losses_unc)
    assert all(math.isfinite(v) for v in losses_rc)
    assert losses_unc == sorted(losses_unc)
    assert losses_unc[1] > losses_unc[0] * 2.0
    assert losses_rc == sorted(losses_rc)
    assert losses_rc[1] > losses_rc[0] * 2.0

    # Normal negative log-SF continuity across z = 25 boundary (no downward jump)
    n_lo = _aft_nll_single("normal", 1.0, 1.0, float("inf"), -24.999999)
    n_hi = _aft_nll_single("normal", 1.0, 1.0, float("inf"), -25.0)
    assert n_hi > n_lo
    assert abs(n_hi - n_lo) < 1e-3

    # Adjacent float32 Logistic interval in the far tail (z_l = 17) must not cancel catastrophically
    y_hi_adj = float(np.nextafter(np.float32(1.0), np.float32(np.inf)))
    step_log = _aft_one_step_leaf("logistic", 1.0, 1.0, y_hi_adj, -17.0, ref_hess=8.28e-8)
    # True g ~= -1, h ~= 8.28e-8 -> step = -g/h > 1e6 (not ~28 from catastrophic cancellation)
    assert step_log > 1e6

    # Adjacent float32 Normal interval at z_l = 6: true g ~= -6, h ~= 1 -> step ~= +6.0
    step_norm = _aft_one_step_leaf("normal", 1.0, 1.0, y_hi_adj, -6.0, ref_hess=1.0)
    np.testing.assert_allclose(step_norm, 6.0, rtol=1e-4, atol=1e-4)


def test_cox_shift_invariance_and_edge_cases():
    """Cox gradients, Hessians, and cox_nll must be invariant to additive score shifts."""
    X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    y = np.array([1.0, 2.0, -2.5, 4.0], dtype=np.float32)
    base_scores = np.array([1.0, 0.2, -0.5, 0.0], dtype=np.float64)

    nlls = []
    steps = []
    for shift in (0.0, 100.0, -1000.0, 1000.0):
        ds = flc.Dataset(X, y, init_score=base_scores + shift, params={"min_data_in_bin": 1, "verbose": -1})
        bst = flc.Booster(
            {
                "device_type": "cpu",
                "objective": "survival_cox",
                "metric": "cox_nll",
                "num_leaves": 2,
                "min_data_in_leaf": 1,
                "min_sum_hessian_in_leaf": 0.0,
                "lambda_l2": 0.0,
                "max_delta_step": 0.0,
                "learning_rate": 1.0,
                "verbose": -1,
            },
            ds,
        )
        nlls.append(float(bst.eval_train()[0][2]))
        bst.update()
        steps.append(bst.predict(X, raw_score=True))

    for val in nlls[1:]:
        np.testing.assert_allclose(val, nlls[0], rtol=1e-10, atol=1e-10)
    for st in steps[1:]:
        np.testing.assert_allclose(st, steps[0], rtol=1e-6, atol=1e-6)

    # Edge cases: singleton, zero events, all tied events
    for y_edge in (
        np.array([2.0], dtype=np.float32),
        np.array([-1.0, -2.0, -3.0], dtype=np.float32),
        np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32),
    ):
        Xe = np.arange(len(y_edge), dtype=np.float32).reshape(-1, 1)
        m = flc.train(
            {
                "device_type": "cpu",
                "objective": "survival_cox",
                "metric": ["cox_nll", "c_index"],
                "min_data_in_leaf": 1,
                "verbose": -1,
            },
            flc.Dataset(Xe, y_edge, params={"min_data_in_bin": 1, "verbose": -1}),
            num_boost_round=3,
        )
        assert np.all(np.isfinite(m.predict(Xe)))


def test_c_index_left_censored_nan_scores_and_early_stopping_direction():
    """Verify left-censored rows are excluded, NaN scores return NaN, and early stopping maximizes c_index."""
    # Row 0: event at 5. Row 1: left-censored [0, 10] (unknown order vs 5). Row 2: event at 10.
    # Only comparable pair is (row 0 at t=5, row 2 at t=10).
    X = np.array([[0.0], [1.0], [2.0]], dtype=np.float32)
    y_lo = np.array([5.0, 0.0, 10.0], dtype=np.float32)
    y_hi = np.array([5.0, 10.0, 10.0], dtype=np.float32)
    # For AFT (higher score = longer survival): row 2 (score 2.0) > row 0 (score 1.0) -> concordant!
    # Row 1 has bad score -100.0; if falsely treated as survivor at t=10, C-index would drop to 0.5.
    ds = flc.Dataset(
        X,
        y_lo,
        label_upper_bound=y_hi,
        init_score=np.array([1.0, -100.0, 2.0], dtype=np.float64),
        params={"verbose": -1},
    )
    bst = flc.Booster(
        {
            "device_type": "cpu",
            "objective": "survival_aft",
            "metric": "c_index",
            "boost_from_average": False,
            "verbose": -1,
        },
        ds,
    )
    assert bst.eval_train()[0][2] == pytest.approx(1.0)

    # Non-finite score (produced via score accumulation overflow) must return NaN cleanly (no UB/OOB)
    ds_nan = flc.Dataset(
        X,
        np.array([1.0, 2.0, 3.0], dtype=np.float32),
        params={"min_data_in_bin": 1, "min_data_in_leaf": 1, "feature_pre_filter": False, "verbose": -1},
    )
    bst_nan = flc.Booster(
        {
            "device_type": "cpu",
            "objective": "survival_cox",
            "metric": ["cox_nll", "c_index"],
            "min_data_in_leaf": 1,
            "min_sum_hessian_in_leaf": 0.0,
            "lambda_l2": 0.0,
            "learning_rate": 1e281,
            "verbose": -1,
        },
        ds_nan,
    )
    for _ in range(3):
        bst_nan.update(fobj=lambda preds, train_data: (np.array([-1e27, 1e27, 0.0]), np.ones(3)))
    evals_nan = {name: val for _, name, val, _ in bst_nan.eval_train()}
    assert math.isnan(evals_nan["c_index"])
    assert math.isnan(evals_nan["cox_nll"])

    # Python early_stopping must MAXIMIZE c_index (higher_better=True)
    rng = np.random.default_rng(77)
    n = 300
    Xf = rng.normal(size=(n, 6)).astype(np.float32)
    t = np.exp(1.0 + 1.2 * Xf[:, 0] - 0.8 * Xf[:, 1] + rng.normal(0, 0.2, size=n)).astype(np.float32)
    dtr = flc.Dataset(Xf[:200], t[:200], params={"verbose": -1})
    dva = dtr.create_valid(Xf[200:], label=t[200:])
    evals = {}
    m = flc.train(
        {
            "device_type": "cpu",
            "objective": "survival_aft",
            "metric": "c_index",
            "learning_rate": 0.1,
            "num_leaves": 15,
            "verbose": -1,
        },
        dtr,
        num_boost_round=30,
        valid_sets=[dva],
        valid_names=["val"],
        callbacks=[flc.early_stopping(5, verbose=False), flc.record_evaluation(evals)],
    )
    scores = evals["val"]["c_index"]
    # Best iteration must achieve the MAXIMUM validation c_index, not the minimum!
    assert scores[m.best_iteration - 1] == pytest.approx(max(scores))
    assert scores[m.best_iteration - 1] > 0.75


def test_aft_reset_parameter_get_eval_after_mutation_and_scale_precision():
    """Verify AFT reset_parameter rebuilds objective/metrics, GetEval refreshes metadata, and scale round-trips."""
    rng = np.random.default_rng(19)
    X = rng.normal(size=(120, 4)).astype(np.float32)
    y_lo = np.exp(0.5 * X[:, 0] + rng.normal(0, 0.3, size=120)).astype(np.float32)
    y_hi = np.where(rng.random(120) < 0.6, y_lo, np.inf).astype(np.float32)
    ds = flc.Dataset(X, y_lo, label_upper_bound=y_hi, params={"verbose": -1})

    bst = flc.Booster(
        {
            "device_type": "cpu",
            "objective": "survival_aft",
            "aft_loss_distribution": "normal",
            "aft_loss_distribution_scale": 1.0,
            "metric": "aft_nll",
            "verbose": -1,
        },
        ds,
    )
    nll_normal = bst.eval_train()[0][2]
    bst.reset_parameter({"aft_loss_distribution": "logistic", "aft_loss_distribution_scale": 2.0})
    nll_logistic = bst.eval_train()[0][2]

    # Must match a fresh Booster constructed directly with logistic/2.0
    bst_fresh = flc.Booster(
        {
            "device_type": "cpu",
            "objective": "survival_aft",
            "aft_loss_distribution": "logistic",
            "aft_loss_distribution_scale": 2.0,
            "metric": "aft_nll",
            "verbose": -1,
        },
        ds,
    )
    assert nll_logistic != pytest.approx(nll_normal)
    assert nll_logistic == pytest.approx(bst_fresh.eval_train()[0][2], rel=1e-12)

    # Mutate Dataset metadata and call eval_train() immediately without calling update() first
    ds.set_label_upper_bound(None)
    assert ds.get_label_upper_bound() is None
    nll_cleared = bst.eval_train()[0][2]
    assert math.isfinite(nll_cleared)
    assert nll_cleared != pytest.approx(nll_logistic)

    # High-precision scale round-trip in model text
    precise_scale = 1.234567890123
    m = flc.train(
        {
            "device_type": "cpu",
            "objective": "survival_aft",
            "aft_loss_distribution": "logistic",
            "aft_loss_distribution_scale": precise_scale,
            "verbose": -1,
        },
        flc.Dataset(X, y_lo, params={"verbose": -1}),
        num_boost_round=3,
    )
    model_str = m.model_to_string()
    obj_line = next(line for line in model_str.splitlines() if line.startswith("objective="))
    scale_token = next(tok for tok in obj_line.split() if tok.startswith("aft_loss_distribution_scale:"))
    parsed_scale = float(scale_token.split(":", 1)[1])
    assert parsed_scale == pytest.approx(precise_scale, rel=1e-15, abs=0.0)


def test_dataset_survival_apis_row_mult_and_validation_guards():
    """Cover create_valid(label_upper_bound), subset clearing, binary save guard, row_mult, and bad inputs."""
    rng = np.random.default_rng(9)
    X = rng.normal(size=(60, 4)).astype(np.float32)
    y_lo = np.exp(rng.normal(0, 0.3, size=60)).astype(np.float32)
    y_hi = np.where(rng.random(60) < 0.5, y_lo, np.inf).astype(np.float32)

    ds = flc.Dataset(X, y_lo, label_upper_bound=y_hi, params={"verbose": -1}).construct()
    np.testing.assert_array_equal(ds.get_label_upper_bound(), y_hi)

    # create_valid with label_upper_bound
    dv = ds.create_valid(X[:10], label=y_lo[:10], label_upper_bound=y_hi[:10]).construct()
    np.testing.assert_array_equal(dv.get_label_upper_bound(), y_hi[:10])

    # Unconstructed subset explicit clear via set_label_upper_bound(None)
    sub = ds.subset(list(range(20)))
    sub.set_label_upper_bound(None)
    sub.construct()
    assert sub.get_label_upper_bound() is None

    # Binary Dataset save/load round-trips label_upper_bound cleanly (#951)
    with tempfile.TemporaryDirectory() as tmpdir:
        bin_path = str(Path(tmpdir) / "surv.bin")
        ds.save_binary(bin_path)
        ds_reloaded = flc.Dataset(bin_path, params={"verbose": -1}).construct()
        np.testing.assert_array_equal(ds_reloaded.get_label_upper_bound(), y_hi)
        np.testing.assert_array_equal(ds_reloaded.get_label(), y_lo)

    # AFT row_mult init score matches physically subsetted data
    mask = np.zeros(60, dtype=np.uint8)
    mask[:30] = 1
    bst_masked = flc.Booster(
        {"device_type": "cpu", "objective": "survival_aft", "verbose": -1},
        flc.Dataset(X, y_lo, params={"verbose": -1}),
    )
    bst_masked.set_row_mult(mask)
    bst_masked.update()

    bst_sub = flc.Booster(
        {"device_type": "cpu", "objective": "survival_aft", "verbose": -1},
        flc.Dataset(X[:30], y_lo[:30], params={"verbose": -1}),
    )
    bst_sub.update()
    # Both have identical initial mean log-time over rows 0..29
    p_mask = np.log(bst_masked.predict(X[:30]))
    p_sub = np.log(bst_sub.predict(X[:30]))
    assert abs(float(np.mean(p_mask)) - float(np.mean(p_sub))) < 0.05

    # Cox rejects row_mult cleanly
    bst_cox = flc.Booster(
        {"device_type": "cpu", "objective": "survival_cox", "verbose": -1},
        flc.Dataset(X, y_lo, params={"verbose": -1}),
    )
    with pytest.raises(flc.basic.FalcataError, match="row_mult is not supported with objective=survival_cox"):
        bst_cox.set_row_mult(mask)

    # Validation guards: negative weights, invalid distribution, Cox with label_upper_bound, invalid valid labels
    w_neg = np.ones(60, dtype=np.float32)
    w_neg[5] = -1.0
    with pytest.raises(flc.basic.FalcataError, match="weights must be finite and non-negative"):
        flc.train({"objective": "survival_cox", "verbose": -1}, flc.Dataset(X, y_lo, weight=w_neg), 2)
    with pytest.raises(flc.basic.FalcataError, match="weights must be finite and non-negative"):
        flc.train({"objective": "survival_aft", "verbose": -1}, flc.Dataset(X, y_lo, weight=w_neg), 2)

    with pytest.raises(flc.basic.FalcataError, match="does not accept label_upper_bound"):
        flc.train({"objective": "survival_cox", "verbose": -1}, ds, 2)

    with pytest.raises(flc.basic.FalcataError, match="Unknown aft_loss_distribution"):
        flc.train(
            {"objective": "survival_aft", "aft_loss_distribution": "laplace", "verbose": -1},
            flc.Dataset(X, y_lo),
            2,
        )

    with pytest.raises(flc.basic.FalcataError, match="Invalid aft_loss_distribution_scale"):
        flc.train(
            {"objective": "survival_aft", "aft_loss_distribution_scale": 1e-200, "verbose": -1},
            flc.Dataset(X, y_lo),
            2,
        )

    # Invalid validation target must be caught by aft_nll metric Init
    ds_tr = flc.Dataset(X, y_lo, params={"verbose": -1})
    ds_bad_val = ds_tr.create_valid(
        X[:5],
        label=np.full(5, 5.0, dtype=np.float32),
        label_upper_bound=np.full(5, 2.0, dtype=np.float32),
    )
    with pytest.raises(flc.basic.FalcataError, match="Invalid aft_nll bounds"):
        flc.train(
            {"objective": "survival_aft", "metric": "aft_nll", "verbose": -1},
            ds_tr,
            num_boost_round=2,
            valid_sets=[ds_bad_val],
        )

    # Distributed (multi-machine / data-parallel) Cox must still be rejected cleanly
    with pytest.raises(flc.basic.FalcataError, match="distributed / row-partitioned"):
        flc.train(
            {
                "device_type": "cpu",
                "num_machines": 2,
                "tree_learner": "data",
                "objective": "survival_cox",
                "verbose": -1,
            },
            flc.Dataset(X, y_lo, params={"device_type": "cpu", "verbose": -1}),
            2,
        )
