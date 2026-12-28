# coding: utf-8
"""Pooled weighted Pearson correlation: the ``pearson`` metric and the ``pearson_*`` ensemble selectors."""

import ctypes
import os

import numpy as np
import pytest
from scipy.optimize import nnls

import falcata as flc
from falcata.basic import _has_metal_predictor

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(os.environ.get("TASK") != "cuda", reason="needs CUDA")),
    pytest.param("metal", marks=pytest.mark.skipif(not _has_metal_predictor(), reason="needs Metal")),
]


def reference(a, b, w=None):
    """Weighted Pearson correlation in extended precision, straight from the definition."""
    w = np.ones(len(a), np.longdouble) if w is None else np.asarray(w, np.longdouble)
    a, b = np.asarray(a, np.longdouble), np.asarray(b, np.longdouble)
    a = a - (w * a).sum() / w.sum()
    b = b - (w * b).sum() / w.sum()
    return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum()))


def metric_value(score, y, w=None, device="cpu", objective="regression", **params):
    """Value of the built-in metric for given raw scores, which a booster without trees takes from the init score."""
    x = np.arange(len(y), dtype=np.float64)[:, None] % 7
    train = flc.Dataset(x, label=np.abs(y) + 1, params={"verbose": -1})
    valid = flc.Dataset(x, label=y, weight=w, init_score=score, reference=train)
    params = {
        "objective": objective,
        "metric": "pearson",
        "device_type": device,
        "verbose": -1,
        **params,
    }
    booster = flc.Booster(params, train)
    booster.add_valid(valid, "v")
    ((_, name, value, higher_better),) = booster.eval_valid()
    assert name == "pearson"
    assert higher_better
    return value


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("n", [20, 5000, 100_003])
def test_metric_matches_reference(device, weighted, n):
    rng = np.random.default_rng(n)
    y = rng.normal(size=n).astype(np.float32)
    score = 0.3 * y + rng.normal(size=n)
    w = (rng.random(n) * (rng.random(n) > 0.2)).astype(np.float32) if weighted else None
    for offset in (0.0, 1e6):
        expected = reference(score + offset, y, w)
        assert metric_value(score + offset, y, w, device) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_metric_first_row_is_an_outlier(device):
    rng = np.random.default_rng(0)
    y = rng.normal(size=5000).astype(np.float32)
    score = y + rng.normal(size=5000)
    score[0] = 1e9
    w = np.ones(5000, np.float32)
    w[0] = 1e-20
    assert metric_value(score, y, w, device) == pytest.approx(reference(score, y, w), abs=1e-9)
    w[0] = 0
    assert metric_value(score, y, w, device) == pytest.approx(reference(score[1:], y[1:]), abs=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_metric_extreme_predictions(device):
    y = np.arange(100, dtype=np.float32) % 2
    for unit in (1e-200, 1e-90, 1e90, 1e200, 1e307):
        assert metric_value(y.astype(np.float64) * unit, y, None, device) == pytest.approx(1)
    raw = np.where(y > 0, 1e154, -1e154)  # squares to values whose difference overflows
    assert metric_value(raw, y, None, device, reg_sqrt=True) == pytest.approx(1)
    # the mean lies further from the first prediction than the largest double
    sign = np.r_[-1, np.ones(1999)]
    assert metric_value(sign * 1.3e154, sign, None, device, reg_sqrt=True) == pytest.approx(1)
    for margin in (-700, 400):
        assert metric_value(margin + y, y, None, device, "poisson") == pytest.approx(1)
    # an infinite prediction without weight does not count
    score, w = y.astype(np.float64), np.ones(100, np.float32)
    score[3], w[3] = 800, 0
    assert metric_value(score, y, w, device, "poisson") == pytest.approx(1)


@pytest.mark.parametrize("device", DEVICES)
def test_metric_degenerate(device):
    y = np.arange(100, dtype=np.float32)
    assert metric_value(np.full(100, 0.1), y, None, device) == 0
    assert metric_value(np.arange(100.0), np.full(100, 0.1), None, device) == 0
    assert metric_value(np.arange(100.0), y, np.zeros(100), device) == 0
    assert metric_value(np.arange(100.0), y, None, device) == pytest.approx(1)
    assert metric_value(-np.arange(100.0), y, None, device) == pytest.approx(-1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["regression", "regression_l1", "fair", "huber"])
def test_metric_uses_converted_output(device, objective):
    rng = np.random.default_rng(1)
    y = rng.normal(size=3000).astype(np.float32)
    score = y + rng.normal(size=3000)
    got = metric_value(score, y, None, device, objective, reg_sqrt=True)
    expected = score if objective == "huber" else np.sign(score) * score**2  # huber ignores reg_sqrt
    assert got == pytest.approx(reference(expected, y), abs=1e-9)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["poisson", "binary"])
def test_metric_other_links(device, objective):
    rng = np.random.default_rng(2)
    y = (rng.random(3000) > 0.5).astype(np.float32)
    x = rng.normal(size=(3000, 3))
    train = flc.Dataset(x, label=y)
    params = {"objective": objective, "metric": "pearson", "device_type": device, "verbose": -1}
    booster = flc.Booster(params, train)
    booster.add_valid(flc.Dataset(x, label=y, reference=train), "v")
    for _ in range(3):
        booster.update()
    ((_, _, value, _),) = booster.eval_valid()
    assert value == pytest.approx(reference(booster.predict(x), y), abs=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_early_stopping_keeps_the_highest_correlation(device):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2000, 10))
    y = x[:, 0] + 3 * rng.normal(size=2000)
    train = flc.Dataset(x[:1000], label=y[:1000])
    history = {}
    booster = flc.train(
        {"objective": "regression", "metric": "pearsonr", "device_type": device, "verbose": -1},
        train,
        200,
        valid_sets=[flc.Dataset(x[1000:], label=y[1000:], reference=train)],
        callbacks=[flc.early_stopping(20, verbose=False), flc.record_evaluation(history)],
    )
    curve = history["valid_0"]["pearson"]
    assert booster.best_iteration == int(np.argmax(curve)) + 1
    assert len(curve) < 200


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weighted", [False, True])
def test_metric_matches_numpy_corrcoef_after_training(device, weighted):
    rng = np.random.default_rng(19)
    x_tr = rng.normal(size=(2000, 12)).astype(np.float32)
    y_tr = (2.0 * x_tr[:, 0] - 1.5 * x_tr[:, 1] + rng.normal(scale=0.5, size=2000)).astype(np.float32)
    x_va = rng.normal(size=(1000, 12)).astype(np.float32)
    y_va = (2.0 * x_va[:, 0] - 1.5 * x_va[:, 1] + rng.normal(scale=0.5, size=1000)).astype(np.float32)
    w_va = (rng.exponential(size=1000) * (rng.random(1000) > 0.15)).astype(np.float32) if weighted else None
    train = flc.Dataset(x_tr, label=y_tr)
    valid = flc.Dataset(x_va, label=y_va, weight=w_va, reference=train)
    history = {}
    booster = flc.train(
        {
            "objective": "regression",
            "metric": "pearson",
            "device_type": device,
            "num_leaves": 31,
            "learning_rate": 0.1,
            "verbose": -1,
        },
        train,
        30,
        valid_sets=[valid],
        valid_names=["valid"],
        callbacks=[flc.record_evaluation(history)],
    )
    reported = history["valid"]["pearson"][-1]
    preds = booster.predict(x_va)
    expected = reference(preds, y_va, w_va) if weighted else float(np.corrcoef(preds, y_va)[0, 1])
    assert reported == pytest.approx(expected, abs=1e-12)


def test_metric_refuses_what_it_cannot_do():
    x = np.random.default_rng(0).normal(size=(100, 2))
    y = np.arange(100) % 3
    with pytest.raises(flc.basic.FalcataError, match="metrics don't match"):
        flc.train({"objective": "multiclass", "num_class": 3, "metric": "pearson", "verbose": -1}, flc.Dataset(x, y), 1)
    params = {"objective": "ordinal_cdf", "ordinal_thresholds": [0.5, 1.5], "metric": "pearson", "verbose": -1}
    with pytest.raises(flc.basic.FalcataError, match="ordinal_cdf"):
        flc.train(params, flc.Dataset(x, y), 1)
    with pytest.raises(flc.basic.FalcataError, match="single-machine"):
        flc.Dataset(x, y, params={"metric": "pearson", "num_machines": 2, "tree_learner": "data"}).construct()


# ---------------------------------------------------------------------------------------------------------- selection


def candidates(rng, n=2000, m=5):
    y = rng.normal(size=n)
    noise = rng.normal(size=(n, m)) @ (np.eye(m) + 0.3)
    return 0.5 * y[:, None] * rng.random(m) + noise, y


def reference_blend(x, y, w):
    """The nonnegative weights with the highest correlation, by SciPy's NNLS on explicitly standardized rows."""
    s = np.sqrt(w)
    xc, yc = x - np.average(x, axis=0, weights=w), y - np.average(y, weights=w)
    xs, ys = xc / np.sqrt((w[:, None] * xc**2).sum(0)), yc / np.sqrt((w * yc**2).sum())
    r = (w[:, None] * xs * ys[:, None]).sum(0)
    if r.max() <= 0:
        return np.eye(x.shape[1])[np.argmax(r)], xs
    u = nnls(s[:, None] * xs, s * ys)[0]
    return u / u.sum(), xs


def predict(result, x):
    return x @ result["weights"] + result["intercept"]


def select(x, y, method="pearson_blend", **kwargs):
    return flc.ensemble.select_and_merge_ensemble(x, y, task="regression", method=method, **kwargs)


def test_issue_example_prefers_the_correlated_candidate():
    y = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    x = np.column_stack([100 * y, 0.1 * np.array([1.0, -1.0, 0.0, 0.0, 0.0])])
    result = select(x, y, "pearson_best")
    assert result["weights"][0] > 0
    assert result["weights"][1] == 0
    np.testing.assert_allclose(predict(result, x), y, atol=1e-12)  # calibrated to the label


@pytest.mark.parametrize("method", ["pearson_best", "pearson_top_k", "pearson_blend"])
@pytest.mark.parametrize("weighted", [False, True])
def test_selection_matches_reference(method, weighted):
    rng = np.random.default_rng(4)
    for _ in range(20):
        x, y = candidates(rng)
        w = rng.random(len(y)) * (rng.random(len(y)) > 0.3) if weighted else np.ones(len(y))
        result = select(x, y, method, top_k=3, sample_weight=w if weighted else None)
        r = np.array([reference(c, y, w) for c in x.T])
        np.testing.assert_allclose(result["model_correlations"], r, atol=1e-12)
        blend, xs = reference_blend(x, y, w)
        order = np.argsort(-r)
        u = {"pearson_best": np.eye(5)[order[0]], "pearson_top_k": np.isin(np.arange(5), order[:3]) / 3}.get(
            method, blend
        )
        expected = reference(xs @ u, y, w)
        assert result["correlation"] == pytest.approx(expected, abs=1e-9)
        assert reference(predict(result, x), y, w) == pytest.approx(expected, abs=1e-9)
        assert result["oof_metric"] == result["correlation"]
        assert (result["weights"] >= 0).all()
        # least-squares calibration: the residual has weighted mean zero and is orthogonal to the prediction
        residual = y - predict(result, x)
        assert abs(np.average(residual, weights=w)) < 1e-9
        assert abs(np.average(residual * predict(result, x), weights=w)) < 1e-9


def test_blend_beats_a_dense_sweep_of_two_candidates():
    rng = np.random.default_rng(5)
    for _ in range(10):
        x, y = candidates(rng, 500, 2)
        z = x / x.std(0)
        best = max(reference(z @ [t, 1 - t], y) for t in np.linspace(0, 1, 501))
        got = select(x, y)["correlation"]
        assert best - 1e-12 <= got <= best + 1e-5


def test_selection_ignores_units():
    rng = np.random.default_rng(6)
    x, y = candidates(rng)
    w, folds = rng.random(len(y)), rng.integers(0, 4, len(y))
    grid = [0.0, 0.3, 1.0]
    base = select(x, y, sample_weight=w, fold_ids=folds, alphas=grid)
    scale, shift = np.array([1e-8, 1.0, 1e9, 3.0, 1e-3]), np.array([5.0, -1e3, 0.0, 1.0, 100.0])
    moved = select(x * scale + shift, y * 1e4 - 7, sample_weight=w * 1e-12, fold_ids=folds, alphas=grid)
    assert moved["alpha"] == base["alpha"]
    assert moved["correlation"] == pytest.approx(base["correlation"], abs=1e-9)
    assert moved["heldout_correlation"] == pytest.approx(base["heldout_correlation"], abs=1e-9)
    np.testing.assert_allclose(moved["weights"] * scale / 1e4, base["weights"], rtol=1e-6)


def test_large_offset_keeps_the_winner():
    y = np.array([0.0, 0.0, 2.0, 2.0, 2.0])
    result = select(np.column_stack([1e16 + y, [0, 0, 2, 2, 4]]), y, "pearson_best")
    assert result["correlation"] == pytest.approx(1)
    assert result["weights"][1] == 0


def test_blend_of_candidates_that_nearly_cancel():
    y = np.array([1.5, -0.5, 0.5, -1.5])
    x = np.array([[1001.0, 999, -999, -1001], [-999, -1001, 1001, 999]]).T
    result = select(x, y)
    assert result["correlation"] == pytest.approx(1)
    np.testing.assert_allclose(predict(result, x), y, atol=1e-6)


@pytest.mark.parametrize("common", [2e6, 1e7])
def test_candidates_that_cancel_to_rounding_noise_are_not_blended(common):
    y = np.array([1.5, -0.5, 0.5, -1.5])
    sign = np.array([1.0, 1, -1, -1])
    x = np.column_stack([sign * common + y, y - sign * common])
    result = select(x, y)
    assert result["correlation"] >= max(reference(x[:, j], y) for j in range(2)) - 1e-12


def test_blend_drops_the_column_whose_weight_becomes_exactly_zero():
    x = np.array([[1.0, 0, 1], [2, -2, -1], [-1, 1, 2], [-2, 2, 0]])
    assert select(x, [2.0, -2, 1, 2])["correlation"] == pytest.approx(1)


def test_blend_with_duplicates_and_many_candidates():
    rng = np.random.default_rng(12)
    x, y = candidates(rng, 3000, 60)
    x = np.column_stack([x, x[:, :20], x[:, :5] * 2 + 1])
    expected = reference_blend(x, y, np.ones(len(y)))
    assert select(x, y)["correlation"] == pytest.approx(reference(expected[1] @ expected[0], y), abs=1e-9)


def test_uncorrelated_candidate_falls_back_to_the_best_single_one():
    result = select(np.array([[0.0], [0], [0], [0], [1], [1]]), [0.0, 2, 2, 2, 1, 2])
    assert result["correlation"] == pytest.approx(0, abs=1e-12)
    assert result["weights"][0] > 0


def test_undefined_heldout_correlation_is_not_replaced():
    x = np.array([[-1.0, 1, 0, 0], [0, 0, -1, 1]]).T
    result = select(x, [-1.0, 1, -1, 1], "pearson_best", fold_ids=[0, 0, 1, 1])
    assert np.isnan(result["oof_metric"])
    assert result["correlation"] == pytest.approx(0.5**0.5)


def test_ties_and_constant_heldout_predictions_do_not_depend_on_units():
    y, folds = np.arange(8.0), np.arange(8) // 4
    for k in (1.0, 5.0, 0.3):
        x = np.column_stack([y, k * (y + np.repeat([5, -5], 4))])
        result = select(x, y, fold_ids=folds, alphas=[0.0, 1.0])
        assert (result["alpha"], result["correlation"]) == (0, pytest.approx(1))
        x = np.column_stack([np.where(folds == 0, y, 0), k * np.where(folds == 1, y, 0)])
        assert np.isnan(select(x, y, "pearson_best", fold_ids=folds)["heldout_correlation"])


def test_without_intercept():
    rng = np.random.default_rng(13)
    x, y = candidates(rng, 600, 3)
    x += 100
    folds = np.arange(600) % 3
    result = select(x, y, "pearson_best", fold_ids=folds, fit_intercept=False)
    assert result["intercept"] == 0
    pred = np.zeros(600)
    for f in range(3):
        part = select(x[folds != f], y[folds != f], "pearson_best", fit_intercept=False)
        pred[folds == f] = x[folds == f] @ part["weights"]
    assert result["heldout_correlation"] == pytest.approx(reference(pred, y), abs=1e-9)


def test_without_intercept_units_do_not_decide_the_sign_of_zero():
    x, y = np.array([5.0, 8, 2, 1, 2, 3]), [-8.0, 5, 0, 1, 2, 3]
    values = [
        select(k * x[:, None], y, "pearson_best", fold_ids=[0, 0, 0, 1, 1, 1], fit_intercept=False)[
            "heldout_correlation"
        ]
        for k in (1, 7, 1 / 3)
    ]
    np.testing.assert_allclose(values, values[0], rtol=1e-9)


def test_top_1_is_the_best_candidate():
    x, y = candidates(np.random.default_rng(17), 500, 7)
    folds = np.arange(500) % 5
    best, top = (select(x, y, m, top_k=1, fold_ids=folds) for m in ("pearson_best", "pearson_top_k"))
    np.testing.assert_array_equal(best["weights"], top["weights"])
    assert best["heldout_correlation"] == top["heldout_correlation"]


def test_offset_beyond_double_precision_warns(capfd):
    x = 1e15 + np.array([[0], [0], [0.125], [0.125]])
    y = np.array([0, 0, 0.7, 0.7])
    flc.Dataset(x, y, params={"verbose": 1}).construct()  # other tests lower the log level
    select(x, y, "pearson_best")
    assert "loses most of its precision" in "".join(capfd.readouterr())
    select(x - 1e15, y, "pearson_best")
    assert "loses most of its precision" not in "".join(capfd.readouterr())


def test_least_squares_through_zero():
    x, y = np.array([[101.0], [102], [103]]), np.array([1.0, 2, 3])
    result = select(x, y, fit_intercept=False)
    assert result["weights"][0] == pytest.approx((x[:, 0] @ y) / (x[:, 0] @ x[:, 0]))
    x, y = np.array([[999999.0], [1000000], [1000001]]), np.array([-1.0, 0, 1])
    result = select(x, y, fit_intercept=False)
    assert result["weights"][0] == pytest.approx((x[:, 0] @ y) / (x[:, 0] @ x[:, 0]))


def test_outlier_with_negligible_weight_in_any_position():
    y, x = np.array([0.0, 0, 1, 2, 3, 4]), np.array([[1e16], [0], [1], [2], [3], [4]])
    w = np.array([1e-32, 1, 1, 1, 1, 1])
    first, last = select(x, y, sample_weight=w), select(x[::-1], y[::-1], sample_weight=w[::-1])
    assert first["correlation"] == pytest.approx(reference(x[:, 0], y, w), abs=1e-6)
    assert last["correlation"] == pytest.approx(first["correlation"], abs=1e-6)


def test_shrinkage_does_not_mix_in_candidates_when_none_correlates():
    x = np.array([[1.0, 0, -1], [1, -1, 0]]).T
    assert select(x, [-1.0, 0, 1], alphas=[1.0])["correlation"] == pytest.approx(-0.5)


def test_uncorrelated_up_to_rounding_counts_as_uncorrelated():
    y = np.array([0.0, 2, 2, 2, 1, 2])
    result = select(np.column_stack([[0, 0, 0, 0, 1, 1], -y]), y, alphas=[1.0])
    assert result["weights"][1] == 0


def test_shrinkage_that_collapses_on_all_rows_is_not_chosen():
    x = np.array([1.0, 1, 2, 2, 3, 3, 4, 4])
    y, folds = [1.0, 2, 1, 2, 3, 4, 3, 4], np.arange(8) // 4
    result = select(np.column_stack([x, -x]), y, alphas=[0.0, 1.0], fold_ids=folds)
    assert result["alpha"] == 0
    assert result["correlation"] == pytest.approx(0.8)


def test_fold_numbering_does_not_matter_with_an_outlier():
    y, x = np.array([0.0, 0, 1, 2, 3, 4]), np.array([[1e16], [0], [1], [2], [3], [4]])
    w = np.array([1e-32, 1, 1, 1, 1, 1])
    for folds in ([0, 1, 1, 2, 2, 2], [1, 0, 0, 2, 2, 2]):
        got = select(x, y, sample_weight=w, fold_ids=folds)["correlation"]
        assert got == pytest.approx(reference(x[:, 0], y, w), abs=1e-6)


def test_raw_weights_at_the_edge_of_the_range():
    u = np.arange(5.0)
    result = select(np.column_stack([u, -1e-200 * u]), 1e200 * u, "pearson_best")
    np.testing.assert_allclose(result["weights"], [1e200, 0])
    with pytest.raises(flc.basic.FalcataError, match="outside the range"):
        select(1e200 * u[:, None], 1e-200 * u, "pearson_best")


def heldout_reference(x, y, w, folds, shrinkage):
    pred = np.zeros(len(y))
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        u, _ = reference_blend(x[tr], y[tr], w[tr])
        mean, sd = np.average(x[tr], axis=0, weights=w[tr]), None
        sd = np.sqrt(np.average((x[tr] - mean) ** 2, axis=0, weights=w[tr]))
        u = ((1 - shrinkage) * u + shrinkage / x.shape[1]) / sd
        z, zt = x[tr] @ u, y[tr]
        zm, ym = np.average(z, weights=w[tr]), np.average(zt, weights=w[tr])
        cov = np.average((z - zm) * (zt - ym), weights=w[tr])
        var, vary = np.average((z - zm) ** 2, weights=w[tr]), np.average((zt - ym) ** 2, weights=w[tr])
        slope = cov / var if cov > 0 else np.sqrt(vary / var)
        pred[te] = ym + slope * (x[te] @ u - zm)
    return reference(pred, y, w)


def test_shrinkage_is_chosen_by_heldout_correlation_on_unequal_folds():
    rng = np.random.default_rng(7)
    grid = [0.0, 0.25, 0.5, 1.0]
    chosen = set()
    for _ in range(12):
        x, y = candidates(rng, 150, 5)
        w = rng.random(150) * (rng.random(150) > 0.1)
        folds = rng.choice(3, 150, p=[0.6, 0.3, 0.1])
        result = select(x, y, sample_weight=w, fold_ids=folds, alphas=grid)
        scores = [heldout_reference(x, y, w, folds, s) for s in grid]
        assert result["alpha"] == grid[int(np.argmax(scores))]
        assert result["heldout_correlation"] == pytest.approx(max(scores), abs=1e-8)
        assert result["oof_metric"] == result["heldout_correlation"]
        chosen.add(result["alpha"])
    assert len(chosen) > 1


@pytest.mark.parametrize("method", ["pearson_best", "pearson_top_k", "pearson_blend"])
@pytest.mark.parametrize("task", ["binary", "regression"])
def test_soft_labels_are_refused(method, task):
    x, y = np.random.default_rng(15).random((2, 200))
    for run in (flc.ensemble.select_and_merge_ensemble, flc.select_ensemble_weights):
        with pytest.raises(
            ValueError, match="is for regression and does not support soft labels|requires task='binary'"
        ):
            run(x[:, None], y, task=task, method=method, soft_labels=True)


def test_diverse_ensemble_refuses_soft_labels():
    x = np.random.default_rng(16).normal(size=(400, 3))
    y = 1 / (1 + np.exp(-x[:, 0]))
    specs = [flc.ModelSpec("a", {"num_leaves": 4}), flc.ModelSpec("b", {"num_leaves": 8})]
    model = flc.DiverseEnsemble(
        task="binary",
        soft_labels=True,
        specs=specs,
        nfold=2,
        num_boost_round=3,
        base_params={"device_type": "cpu", "verbose": -1},
    ).fit(x, y)
    before = model.predict(x)
    with pytest.raises(ValueError, match="is for regression and does not support soft labels"):
        model.select("pearson_blend")
    np.testing.assert_array_equal(model.predict(x), before)


def test_threads_do_not_change_the_result():
    x, y = candidates(np.random.default_rng(8), 50_000, 7)
    folds = np.arange(len(y)) % 5
    a, b = (select(x, y, fold_ids=folds, alphas=[0.0, 0.5], num_threads=t) for t in (1, 7))
    np.testing.assert_array_equal(a["weights"], b["weights"])
    assert (a["intercept"], a["heldout_correlation"]) == (b["intercept"], b["heldout_correlation"])


def test_degenerate_candidates_and_errors():
    x, y = candidates(np.random.default_rng(9))
    x[:, 2] = 0.1
    result = select(x, y)
    assert result["weights"][2] == 0
    assert np.isnan(result["model_correlations"][2])
    # nothing correlates positively: the least bad candidate, without turning it around
    negative = np.column_stack([-y, -y + np.random.default_rng(0).normal(size=len(y))])
    result = select(negative, y)
    assert result["weights"][0] == 0
    assert result["weights"][1] > 0
    assert result["correlation"] < 0
    error = flc.basic.FalcataError
    with pytest.raises(error, match="label is constant"):
        select(x, np.full(len(y), 0.1))
    with pytest.raises(error, match="every candidate is constant"):
        select(np.full((len(y), 2), 0.1), y)
    with pytest.raises(error, match="weight"):
        select(x, y, sample_weight=np.zeros(len(y)))
    with pytest.raises(error, match="needs fold_ids"):
        select(x, y, alphas=[0.0, 1.0])
    with pytest.raises(error, match=r"\[0, 1\]"):
        select(x, y, alphas=[1.5])
    with pytest.raises(error, match="blend only"):
        select(x, y, "pearson_best", alphas=[0.5])
    # the validation shared with the target-free blend accepts a missing label, this function must not
    x64, weights, null = x.astype(np.float64), np.empty(5), ctypes.c_void_p()
    status = flc.basic._LIB.FLC_EnsembleSelectPearson(
        x64.ctypes.data_as(ctypes.c_void_p), null, null, null, ctypes.c_int64(len(y)), 5, 0, 1, null, 0, 1,
        null, null, null, 0, 1, weights.ctypes.data_as(ctypes.c_void_p), null, null, null, null, null, null,
    )  # fmt: skip
    assert status == -1
    with pytest.raises(ValueError, match="regression"):
        flc.select_ensemble_weights(x, y > 0, task="binary", method="pearson_best")


def test_best_matches_a_blend_of_one_candidate():
    x, y = candidates(np.random.default_rng(14), 900, 40)
    folds, w = np.arange(900) % 4, np.random.default_rng(15).random(900)
    best = select(x, y, "pearson_best", fold_ids=folds, sample_weight=w)
    top = select(x, y, "pearson_top_k", top_k=1, fold_ids=folds, sample_weight=w)
    np.testing.assert_allclose(best["weights"], top["weights"], rtol=1e-12)
    assert best["heldout_correlation"] == pytest.approx(top["heldout_correlation"], abs=1e-12)


def test_small_but_informative_heldout_predictions():
    y = np.array([-1.0, 0, 1, -1, 0, 1])
    result = select(1e6 + y[:, None], y, "pearson_best", fold_ids=np.arange(6) // 3, fit_intercept=False)
    assert result["heldout_correlation"] == pytest.approx(1, abs=1e-6)


def test_heldout_correlation_with_a_negligible_outlier():
    x = np.array([0.0, 1, 2, 3, 4, 1e16])
    w = [1, 1, 1, 1, 1, 1e-32]
    result = select(x[:, None], x, sample_weight=w, fold_ids=[0, 0, 1, 1, 2, 2], alphas=[0.0, 1.0])
    assert result["heldout_correlation"] == pytest.approx(1)


def test_heldout_predictions_that_cancel_are_constant():
    u = np.array([-1.0, -1, 1, 1])
    x = np.r_[np.outer(u, [-6, 1, 6, 3]), np.outer(u, [1, -1, 3, 1])]
    for unit in (1, 1 / 3, 7):
        scaled = x * [1, 1, unit, 1]
        assert select(scaled, np.r_[u, u], fold_ids=np.arange(8) // 4, alphas=[0.0, 1.0])["alpha"] == 0


def test_candidate_ties_do_not_depend_on_units():
    y = [2.0, -1, 0, 4, 5, 3, 5, 5]
    a = np.array([0.0, -3, -3, 2, -4, 2, -3, 3])
    b = a.copy()
    b[[4, 7]] = a[[7, 4]]
    for unit in (1, 7, 1 / 3, 1e5):
        assert select(np.column_stack([a, b * unit]), y, method="pearson_best")["weights"][1] == 0


def test_heldout_ties_do_not_depend_on_units():
    y, f = np.array([-1.0, 1, -1, 1] * 2), np.arange(8) // 4
    chosen = set()
    for k in (1.0, 5.0, 0.7):
        x = np.column_stack([y * f, y * (1 - f), k * np.array([-2.0, 0, 0, 2] * 2)])
        chosen.add(select(x, y, fold_ids=f, alphas=[0.25, 1.0])["alpha"])
    assert len(chosen) == 1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["pearson_best", "pearson_top_k", "pearson_blend"])
def test_diverse_ensemble_converts_link_functions(method, device):
    rng = np.random.default_rng(16)
    x = rng.normal(size=(1500, 4))
    y = rng.poisson(np.exp(1 + 0.8 * x[:, 0])).astype(float)
    specs = [
        flc.ModelSpec("poisson", {"objective": "poisson", "num_leaves": 7}),
        flc.ModelSpec("l2", {"objective": "regression", "num_leaves": 7}),
        flc.ModelSpec("sqrt", {"objective": "regression", "reg_sqrt": True, "num_leaves": 15}),
    ]
    params = {"device_type": device, "verbose": -1}
    ensemble = flc.DiverseEnsemble(
        task="regression", specs=specs, nfold=3, num_boost_round=20, base_params=params, include_oblique=False
    ).fit(x, y)
    selection = ensemble.select(method, top_k=2)

    raw = ensemble.oof_raw_
    oof = np.column_stack([np.exp(raw[:, 0]), raw[:, 1], np.sign(raw[:, 2]) * raw[:, 2] ** 2])
    expected = select(oof, ensemble.y_train_, method=method, fold_ids=ensemble.fold_ids_, top_k=2)
    np.testing.assert_allclose(selection.weights, expected["weights"], rtol=1e-9)
    assert selection.oof_metric == pytest.approx(expected["heldout_correlation"], abs=1e-12)

    # folds are averaged as raw scores, families as predictions
    families = [[b.predict(x, raw_score=True) for b in folds] for folds in ensemble.family_boosters_]
    score = np.mean(families, axis=1).T
    converted = np.column_stack([np.exp(score[:, 0]), score[:, 1], np.sign(score[:, 2]) * score[:, 2] ** 2])
    np.testing.assert_allclose(ensemble.predict(x), predict(expected, converted), rtol=1e-6)


def fit_with_signed_magnitude(device, y_of, *extra):
    rng = np.random.default_rng(19)
    x = rng.normal(size=(1500, 4))
    y = y_of(x, rng)
    specs = [
        flc.ModelSpec("l2", {"objective": "regression", "num_leaves": 2}),  # weak, so that "best" is the next one
        flc.ModelSpec("signed", {"num_leaves": 7}, signed_magnitude=True),
        *extra,
    ]
    ensemble = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=20,
        base_params={"device_type": device, "verbose": -1},
        include_oblique=False,
    ).fit(x, y)
    return ensemble, x


def family_predictions(ensemble, x):
    """Predictions of every family by itself: a signed candidate, or the mean raw score of the folds, converted."""
    columns = []
    for i, (spec, folds) in enumerate(zip(ensemble.specs_, ensemble.family_boosters_, strict=True)):
        if spec.signed_magnitude is not None:
            assert not folds
            columns.append(ensemble._signed_models_[i].predict(x))
        else:
            score = np.mean([b.predict(x, raw_score=True) for b in folds], axis=0)
            columns.append(np.exp(score) if spec.name == "poisson" else score)
    return np.column_stack(columns)


@pytest.mark.parametrize("device", DEVICES)
def test_signed_magnitude_with_a_link_family(device):
    poisson = flc.ModelSpec("poisson", {"objective": "poisson", "num_leaves": 7})
    ensemble, x = fit_with_signed_magnitude(
        device, lambda x, rng: rng.poisson(np.exp(1 + 0.6 * x[:, 0])).astype(float), poisson
    )
    oof = ensemble.oof_raw_.copy()
    oof[:, 2] = np.exp(oof[:, 2])
    columns = family_predictions(ensemble, x)
    for method, count in [("pearson_best", 1), ("pearson_top_k", 3), ("pearson_blend", None)]:
        selection = ensemble.select(method, top_k=3)
        expected = select(oof, ensemble.y_train_, method=method, fold_ids=ensemble.fold_ids_, top_k=3)
        np.testing.assert_allclose(selection.weights, expected["weights"], rtol=1e-9)
        assert count is None or np.count_nonzero(selection.weights) == count
        np.testing.assert_allclose(ensemble.predict(x), predict(expected, columns), rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_signed_magnitude_selection_exports_and_survives_a_failure(device, tmp_path):
    ensemble, x = fit_with_signed_magnitude(
        device, lambda x, rng: x[:, 0] * np.exp(x[:, 1]) + 0.3 * rng.normal(size=len(x))
    )
    columns = family_predictions(ensemble, x)
    for method in ["pearson_best", "pearson_top_k", "pearson_blend"]:
        ensemble.select(method, top_k=2)
        expected = select(ensemble.oof_raw_, ensemble.y_train_, method=method, fold_ids=ensemble.fold_ids_, top_k=2)
        assert expected["weights"][1] > 0
        by_hand = predict(expected, columns)
        np.testing.assert_allclose(ensemble.predict(x), by_hand, rtol=1e-6, atol=1e-9)
        path = tmp_path / f"{method}.txt"
        ensemble.to_booster().save_model(path)
        np.testing.assert_allclose(flc.Booster(model_file=path).predict(x), by_hand, rtol=1e-6, atol=1e-9)

        before = ensemble.predict(x)
        with pytest.raises(flc.basic.FalcataError, match="shrinkage"):
            ensemble.select("pearson_blend", alphas=[2.0])
        np.testing.assert_array_equal(ensemble.predict(x), before)


def test_link_functions_change_the_choice():
    """The better log-scale scores belong to the worse predictions."""
    rng = np.random.default_rng(17)
    x, noise = rng.normal(size=(2000, 1)), rng.normal(size=2000)
    y = np.exp(2 * x[:, 0])
    params = {"verbose": -1, "device_type": "cpu"}
    poisson = flc.train({**params, "objective": "poisson"}, flc.Dataset(x, y), 2)
    l2 = flc.train({**params, "objective": "regression"}, flc.Dataset(x, y), 2)
    raw = np.column_stack([np.log(y), y + 2 * noise])  # exact after conversion, but a poor fit before it
    members = {"member_boosters": [poisson, l2], "member_family_ids": [0, 1]}
    assert select(raw, y, method="pearson_best")["weights"][0] == 0
    result = select(raw, y, method="pearson_best", **members)
    assert result["weights"] == pytest.approx([1, 0])
    assert result["correlation"] == pytest.approx(1)
    assert result["merged_booster"] is None  # one booster cannot scale and shift predictions behind a link
    raw[:, 0] = np.log(rng.permutation(y))
    result = select(raw, y, method="pearson_best", **members)
    np.testing.assert_allclose(result["merged_booster"].predict(x), predict(result, np.outer(l2.predict(x), [0, 1])))


def test_failed_selection_keeps_the_previous_one():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(600, 4))
    params = {"device_type": "cpu", "verbose": -1}
    specs = [flc.ModelSpec(str(leaves), {"num_leaves": leaves}) for leaves in (4, 15)]
    ensemble = flc.DiverseEnsemble(
        task="regression", specs=specs, nfold=2, num_boost_round=5, device_type="cpu", base_params=params
    ).fit(x, x[:, 0])
    before = ensemble.predict(x)
    assert before.std() > 0
    with pytest.raises(flc.basic.FalcataError, match="shrinkage"):
        ensemble.select("pearson_blend", alphas=[2.0])
    np.testing.assert_array_equal(ensemble.predict(x), before)


def test_multiclass_ensemble_refuses_pearson_unchanged():
    rng = np.random.default_rng(18)
    x = rng.normal(size=(600, 3))
    ensemble = flc.DiverseEnsemble(
        task="multiclass", num_class=3, nfold=2, num_boost_round=3, device_type="cpu", base_params={"verbose": -1}
    ).fit(x, np.digitize(x[:, 0], [-0.5, 0.5]))
    before = ensemble.predict(x)
    with pytest.raises(ValueError, match="only valid for regression"):
        ensemble.select("pearson_blend")
    np.testing.assert_array_equal(ensemble.predict(x), before)


def test_merged_booster_predicts_the_selected_blend(tmp_path):
    rng = np.random.default_rng(10)
    x = rng.normal(size=(1200, 6))
    y = x[:, 0] + np.sin(x[:, 1]) + rng.normal(size=1200)
    folds = np.arange(1200) % 3
    oof, boosters, families = np.zeros((1200, 3)), [], []
    for family, leaves in enumerate([3, 15, 63]):
        for f in range(3):
            tr = folds != f
            params = {"objective": "regression", "num_leaves": leaves, "verbose": -1, "device_type": "cpu"}
            booster = flc.train(params, flc.Dataset(x[tr], y[tr]), 20)
            oof[~tr, family] = booster.predict(x[~tr])
            boosters.append(booster)
            families.append(family)
    result = select(oof, y, fold_ids=folds, alphas=[0.0, 0.5], member_boosters=boosters, member_family_ids=families)
    mean = np.column_stack([np.mean([b.predict(x) for b in boosters[3 * i : 3 * i + 3]], axis=0) for i in range(3)])
    merged = result["merged_booster"]
    batch = merged.predict(x)
    np.testing.assert_allclose(batch, predict(result, mean), atol=1e-9)
    # a single row gets the same prediction as in a batch: nothing is standardized at prediction time
    np.testing.assert_array_equal([merged.predict(x[i : i + 1])[0] for i in range(50)], batch[:50])
    selected = np.flatnonzero(result["weights"])
    rest = [i for i in range(9) if families[i] != selected[0]]
    with pytest.raises(flc.basic.FalcataError, match="no member booster"):
        select(oof, y, member_boosters=[boosters[i] for i in rest], member_family_ids=[families[i] for i in rest])
    path = tmp_path / "merged.txt"
    merged.save_model(path)
    np.testing.assert_array_equal(flc.Booster(model_file=path).predict(x), batch)


def run_fuzz(seed, device="cpu"):
    """One random case against NumPy and SciPy. Several hundred were run for the pull request."""
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(12, 400)), int(rng.integers(1, 9))
    x, y = candidates(rng, n, m)
    if rng.random() < 0.3:
        x = np.round(x)
    if rng.random() < 0.2:
        x[:, rng.integers(m)] = 0.1
    x = x * 10.0 ** rng.integers(-6, 7, m) + rng.normal(size=m) * 10.0 ** rng.integers(-3, 3)
    y = y * 10.0 ** rng.integers(-6, 7) + rng.integers(-5, 5)
    w = (
        rng.exponential(size=n) * (rng.random(n) > 0.3) * 10.0 ** rng.integers(-9, 9)
        if rng.random() < 0.6
        else np.ones(n)
    )
    used = np.ptp(x[w > 0], axis=0) > 0
    if not used.any() or (w > 0).sum() < 3:
        return
    result = select(x, y, sample_weight=w)
    r = np.array([reference(c, y, w) if u else np.nan for c, u in zip(x.T, used, strict=True)])
    np.testing.assert_allclose(result["model_correlations"], r, atol=1e-7)
    u, xs = reference_blend(x[:, used], y, w)
    assert result["correlation"] == pytest.approx(reference(xs @ u, y, w), abs=1e-6)
    assert reference(predict(result, x), y, w) == pytest.approx(result["correlation"], abs=1e-6)
    j = int(np.argmax(used))
    y32, w32 = y.astype(np.float32), w.astype(np.float32)
    assert metric_value(x[:, j], y32, w32, device) == pytest.approx(reference(x[:, j], y32, w32), abs=1e-7)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(40))
def test_fuzz(seed, device):
    run_fuzz(seed, device)
