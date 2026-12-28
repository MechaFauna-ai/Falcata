"""reg_sqrt: metrics reported during training describe what predict() returns, whatever the objective and device."""

import math
import os

import numpy as np
import pytest

import falcata as flc

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(os.getenv("TASK") != "cuda", reason="needs CUDA")),
]
# every regression objective that accepts reg_sqrt; huber turns it off
OBJECTIVES = ["regression", "regression_l1", "huber", "fair", "quantile", "mape"]

ALPHA, FAIR_C, RHO, DISPERSION = 0.4, 1.5, 1.3, 2.0
PARAMS = {
    "alpha": ALPHA,
    "fair_c": FAIR_C,
    "tweedie_variance_power": RHO,
    "negbin_dispersion": DISPERSION,
    "focal_gamma": 2.0,
    "num_leaves": 15,
    "verbose": -1,
}


def _mean(loss):
    return lambda y, p, w, g: np.average(loss(y, p), weights=w)


def _positive(loss):
    return _mean(lambda y, p: loss(y, np.maximum(p, 1e-10)))


def _cross_entropy(y, p):
    return -(y * np.log(np.maximum(p, 1e-12)) + (1 - y) * np.log(np.maximum(1 - p, 1e-12)))


def _lgamma(x):
    return np.array([math.lgamma(v) for v in x])


def _r2(y, p, w, g):
    return 1 - np.average((y - p) ** 2, weights=w) / np.average((y - np.average(y, weights=w)) ** 2, weights=w)


def _era_corrs(y, p, w, g):
    corrs = []
    for era in np.unique(g):
        rows = g == era
        cov = np.cov(y[rows], p[rows], aweights=w[rows])
        corrs.append(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]))
    return np.array(corrs)


def _era_sharpe(y, p, w, g):
    corrs = _era_corrs(y, p, w, g)
    return corrs.mean() / corrs.std(ddof=1)


def _rate_gap(rows_of, hit_of):
    def gap(y, p, w, g):
        rates = [np.average(hit_of(p)[k], weights=w[k]) for k in ((g == v) & rows_of(y) for v in np.unique(g))]
        return max(rates) - min(rates)

    return gap


_fpr = _rate_gap(lambda y: y == 0, lambda p: p >= 0.5)
_fnr = _rate_gap(lambda y: y == 1, lambda p: p < 0.5)

# metrics by the labels they need; each maps (label, prediction, weight, group) to the value
METRICS = {
    "signed": {
        "l2": _mean(lambda y, p: (y - p) ** 2),
        "rmse": lambda *a: np.sqrt(METRICS["signed"]["l2"](*a)),
        "l1": _mean(lambda y, p: abs(y - p)),
        "quantile": _mean(lambda y, p: np.maximum(ALPHA * (y - p), (ALPHA - 1) * (y - p))),
        "huber": _mean(lambda y, p: np.where(abs(y - p) <= ALPHA, (y - p) ** 2 / 2, ALPHA * (abs(y - p) - ALPHA / 2))),
        "fair": _mean(lambda y, p: FAIR_C * abs(y - p) - FAIR_C**2 * np.log1p(abs(y - p) / FAIR_C)),
        "mape": _mean(lambda y, p: abs(y - p) / np.maximum(1, abs(y))),
        "r2": _r2,
        "era_corr": lambda *a: _era_corrs(*a).mean(),
        "era_sharpe": _era_sharpe,
    },
    "positive": {
        "poisson": _positive(lambda y, p: p - y * np.log(p)),
        "poisson_deviance": _positive(lambda y, p: 2 * (y * np.log(y / p) - y + p)),
        "gamma": _mean(lambda y, p: y / p + np.log(p)),
        "gamma_deviance": lambda y, p, w, g: 2 * np.sum(w * (y / p - np.log(y / p) - 1)),
        "mean_gamma_deviance": _positive(lambda y, p: 2 * (y / p - np.log(y / p) - 1)),
        "tweedie": _positive(lambda y, p: -y * p ** (1 - RHO) / (1 - RHO) + p ** (2 - RHO) / (2 - RHO)),
        "tweedie_deviance": _positive(
            lambda y, p: (
                2
                * (
                    y ** (2 - RHO) / ((1 - RHO) * (2 - RHO))
                    - y * p ** (1 - RHO) / (1 - RHO)
                    + p ** (2 - RHO) / (2 - RHO)
                )
            )
        ),
        "negbin": _positive(
            lambda y, p: (
                math.lgamma(DISPERSION)
                + _lgamma(y + 1)
                - _lgamma(y + DISPERSION)
                + DISPERSION * np.log((p + DISPERSION) / DISPERSION)
                + y * np.log((p + DISPERSION) / p)
            )
        ),
        "negbin_deviance": _positive(
            lambda y, p: 2 * (y * np.log(y / p) - (y + DISPERSION) * np.log((y + DISPERSION) / (p + DISPERSION)))
        ),
    },
    "binary": {
        "binary_logloss": _mean(lambda y, p: -np.log(np.maximum(np.where(y == 1, p, 1 - p), 1e-15))),
        "binary_error": _mean(lambda y, p: (p > 0.5) != (y == 1)),
        "binary_focal": _mean(
            lambda y, p: (
                -((1 - np.where(y == 1, p, 1 - p)) ** 2) * np.log(np.maximum(np.where(y == 1, p, 1 - p), 1e-15))
            )
        ),
        "cross_entropy": _mean(_cross_entropy),
        "kullback_leibler": _mean(_cross_entropy),  # labels of 0 and 1 have no entropy
        "cross_entropy_lambda": lambda y, p, w, g: np.mean(_cross_entropy(y, 1 - np.exp(-w * p))),
        "fpr_diff": _fpr,
        "fnr_diff": _fnr,
        "equalized_odds_diff": lambda *a: max(_fpr(*a), _fnr(*a)),
        "demographic_parity_diff": _rate_gap(lambda y: y >= 0, lambda p: p >= 0.5),
    },
}


def _data(kind, n=3000):
    rng = np.random.default_rng(5)
    x = rng.normal(size=(n, 4))
    signal = 3 * np.sign(x[:, 0]) * x[:, 0] ** 2 + x[:, 1] + rng.normal(size=n)
    if kind == "signed":
        y = signal
    elif kind == "positive":
        y = 1 + rng.poisson(np.exp(1 + 0.7 * x[:, 0]))
    else:
        y = signal > 0
    return x, y.astype(np.float32), rng.uniform(0.5, 2, size=n).astype(np.float32), np.arange(n) % 5


def _train(objective, device, kind, metrics, rounds, weighted=True, callbacks=(), **params):
    x, y, w, g = _data(kind)
    w = w if weighted else np.ones_like(w)
    group = "constraint_group" if kind == "binary" else "era"
    train, valid = slice(0, 2000), slice(2000, None)

    def dataset(rows, reference=None):
        weight = w[rows] if weighted else None
        return flc.Dataset(x[rows], y[rows], weight=weight, reference=reference, **{group: g[rows]})

    data, result = dataset(train), {}
    booster = flc.train(
        {**PARAMS, "objective": objective, "reg_sqrt": True, "metric": metrics, "device_type": device, **params},
        data,
        rounds,
        valid_sets=[dataset(valid, data)],
        callbacks=[flc.record_evaluation(result), *callbacks],
    )
    rows = [a[valid].astype(np.float64) for a in (y, w)]
    return booster, result["valid_0"], x[valid], *rows, g[valid]


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("kind", list(METRICS))
@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.parametrize("device", DEVICES)
def test_metrics_describe_predictions(device, objective, kind, weighted):
    booster, reported, x, y, w, g = _train(objective, device, kind, list(METRICS[kind]), 20, weighted)
    assert set(reported) == set(METRICS[kind])
    pred, raw = booster.predict(x), booster.predict(x, raw_score=True)
    assert np.array_equal(pred, raw) == (objective == "huber")
    for name, reference in METRICS[kind].items():
        assert reported[name][-1] == pytest.approx(reference(y, pred, w, g), rel=1e-5, abs=1e-7), name


@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.parametrize("device", DEVICES)
def test_early_stopping_uses_converted_scores(device, objective):
    # two runs are compared: their models have to be the same
    params = {"learning_rate": 0.3, "num_leaves": 63, "cuda_plan": "auto,nonquant_deterministic:on"}
    booster, reported, x, y, w, g = _train(objective, device, "signed", "rmse", 150, **params)
    rmse = [METRICS["signed"]["rmse"](y, booster.predict(x, num_iteration=i + 1), w, g) for i in range(150)]
    assert reported["rmse"] == pytest.approx(rmse, rel=1e-5)

    stopping = [flc.early_stopping(10, verbose=False)]
    stopped, reported, *_ = _train(objective, device, "signed", "rmse", 150, callbacks=stopping, **params)
    assert stopped.best_iteration == int(np.argmin(rmse[: len(reported["rmse"])])) + 1
