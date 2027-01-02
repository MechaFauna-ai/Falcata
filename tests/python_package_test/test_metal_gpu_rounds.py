# coding: utf-8
"""Boosting rounds that stay on the GPU (MetalRoundTrainer), against the path that computes gradients on the host."""

from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _has_metal_predictor

pytestmark = pytest.mark.skipif(
    not _has_metal_predictor(),
    reason="Requires Apple Silicon Metal backend",
)

ROUNDS = 25
OBJECTIVES = ["regression", "binary", "multiclass"]


def _data(objective: str, n: int = 9000, m: int = 12, seed: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, m))
    X[rng.random((n, m)) < 0.05] = np.nan
    signal = np.nan_to_num(X) @ rng.standard_normal(m) + 0.5 * rng.standard_normal(n)
    if objective == "regression":
        return X, signal
    if objective == "binary":
        return X, (signal > 0.7).astype(np.float64)
    return X, np.digitize(signal, np.quantile(signal, [0.3, 0.5, 0.8])).astype(np.float64)


def _params(objective: str, **extra: Any) -> Dict[str, Any]:
    params = {
        "objective": objective,
        "metric": {"regression": "l2", "binary": "binary_logloss", "multiclass": "multi_logloss"}[objective],
        "device_type": "metal",
        "num_leaves": 31,
        "max_depth": 5,
        "learning_rate": 0.1,
        "verbosity": -1,
    }
    if objective == "multiclass":
        params["num_class"] = 4
    return {**params, **extra}


def _loss(objective: str, y: np.ndarray, p: np.ndarray, w: Any = None) -> float:
    if objective == "regression":
        row = (y - p) ** 2
    elif objective == "binary":
        row = -np.log(np.where(y > 0, p, 1.0 - p))
    else:
        row = -np.log(p[np.arange(len(y)), y.astype(int)])
    return float(np.average(row, weights=w))


def _without_rounds(monkeypatch: pytest.MonkeyPatch, *args: Any, **kwargs: Any) -> flc.Booster:
    with monkeypatch.context() as m:
        m.setenv("FALCATA_METAL_GPU_ROUNDS", "0")
        return flc.train(*args, **kwargs)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_rounds_run_on_the_gpu(objective: str, capfd: pytest.CaptureFixture) -> None:
    X, y = _data(objective)
    flc.train(_params(objective, verbosity=2), flc.Dataset(X, y), num_boost_round=3)
    captured = capfd.readouterr()
    assert "Boosting rounds run on the GPU" in captured.out + captured.err


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("shape", [{}, {"max_depth": -1, "num_leaves": 40}, {"feature_fraction": 0.6}])
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_rounds_match_host_gradients(
    monkeypatch: pytest.MonkeyPatch, objective: str, shape: Dict[str, Any], weighted: bool
) -> None:
    X, y = _data(objective)
    w = np.random.default_rng(1).uniform(0.2, 3.0, len(y)) if weighted else None
    params = _params(objective, **shape)
    gpu = flc.train(params, flc.Dataset(X, y, weight=w), num_boost_round=ROUNDS)
    host = _without_rounds(monkeypatch, params, flc.Dataset(X, y, weight=w), num_boost_round=ROUNDS)
    assert gpu.num_trees() == host.num_trees()
    loss_gpu, loss_host = (_loss(objective, y, b.predict(X), w) for b in (gpu, host))
    # Gradients in single precision can only flip splits that tie, so the fit is equally good.
    np.testing.assert_allclose(loss_gpu, loss_host, rtol=2e-3)
    if objective == "regression":
        # No exp() in these gradients: they are equal to the last bit, and so are the trees.
        np.testing.assert_allclose(gpu.predict(X), host.predict(X), rtol=0, atol=1e-12)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize(
    "extra",
    [
        {"objective": "huber", "alpha": 0.7},
        {"objective": "fair", "fair_c": 1.5},
        {"objective": "poisson"},
        {"objective": "gamma"},
        {"objective": "tweedie", "tweedie_variance_power": 1.3},
        {"objective": "cross_entropy"},
        {"objective": "multiclassova", "num_class": 4, "sigmoid": 0.8},
        {"objective": "multiclassova", "num_class": 4, "is_unbalance": True},
    ],
    ids=lambda e: "-".join(str(v) for v in e.values()),
)
def test_other_objectives_match_host_gradients(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture, extra: Dict[str, Any], weighted: bool
) -> None:
    objective = extra["objective"]
    X, signal = _data("regression")
    if objective in ("poisson", "tweedie"):
        y = np.random.default_rng(2).poisson(np.exp(0.3 * signal)).astype(np.float64)
    elif objective == "gamma":
        y = np.exp(0.3 * signal)
    elif objective == "cross_entropy":
        y = 1.0 / (1.0 + np.exp(-signal))
    elif objective == "multiclassova":
        X, y = _data("multiclass")
    else:
        y = signal
    w = np.random.default_rng(1).uniform(0.2, 3.0, len(y)) if weighted else None
    if weighted:
        w[::50] = 0.0
    params = {**_params("regression"), "metric": objective, "verbosity": 2, **extra}
    losses = []
    for train in (flc.train, lambda *a, **k: _without_rounds(monkeypatch, *a, **k)):
        booster = train(params, flc.Dataset(X, y, weight=w), num_boost_round=ROUNDS, keep_training_booster=True)
        assert booster.num_trees() == ROUNDS * extra.get("num_class", 1)
        losses.append(booster.eval_train()[0][2])
    captured = capfd.readouterr()
    assert (captured.out + captured.err).count("Boosting rounds run on the GPU") == 1
    np.testing.assert_allclose(losses[0], losses[1], rtol=2e-3)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_training_scores_match_the_model(objective: str) -> None:
    """The scores that stay on the GPU are what the trees predict, whenever they are read."""
    X, y = _data(objective)
    Xv, yv = _data(objective, n=3000, seed=6)
    train = flc.Dataset(X, y)
    history: Dict[str, Dict[str, List[float]]] = {}
    booster = flc.train(
        _params(objective),
        train,
        num_boost_round=ROUNDS,
        valid_sets=[train, flc.Dataset(Xv, yv, reference=train)],
        valid_names=["train", "valid"],
        callbacks=[flc.record_evaluation(history)],
    )
    metric = _params(objective)["metric"]
    for i in (0, 1, 2, 3, 7, ROUNDS - 1):
        for name, (A, b) in {"train": (X, y), "valid": (Xv, yv)}.items():
            expected = _loss(objective, b, booster.predict(A, num_iteration=i + 1))
            np.testing.assert_allclose(history[name][metric][i], expected, rtol=1e-6)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_rollback_discards_queued_rounds(objective: str) -> None:
    X, y = _data(objective)
    params = _params(objective, feature_fraction=0.7)
    booster = flc.Booster(params, flc.Dataset(X, y))
    for _ in range(12):
        booster.update()
    for _ in range(3):
        booster.rollback_one_iter()
    for _ in range(6):
        booster.update()
    assert booster.current_iteration() == 15
    np.testing.assert_allclose(booster.eval_train()[0][2], _loss(objective, y, booster.predict(X)), rtol=1e-6)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_learning_rate_schedule(monkeypatch: pytest.MonkeyPatch, objective: str) -> None:
    X, y = _data(objective)
    rates = [0.2] * 6 + [0.1] * 6 + [0.1 * 0.9**i for i in range(8)]
    args = (_params(objective), flc.Dataset(X, y, free_raw_data=False))
    kwargs = {"num_boost_round": len(rates), "callbacks": [flc.reset_parameter(learning_rate=rates)]}
    gpu = flc.train(*args, **kwargs)
    host = _without_rounds(monkeypatch, *args, **kwargs)
    shrinkage = [t["shrinkage"] for t in gpu.dump_model()["tree_info"]]
    assert shrinkage == [t["shrinkage"] for t in host.dump_model()["tree_info"]]
    np.testing.assert_allclose(_loss(objective, y, gpu.predict(X)), _loss(objective, y, host.predict(X)), rtol=2e-3)


def test_new_tree_shape_while_rounds_are_queued() -> None:
    X, y = _data("regression")
    booster = flc.Booster(_params("regression"), flc.Dataset(X, y))
    for _ in range(8):
        booster.update()
    booster.reset_parameter({"num_leaves": 255, "max_depth": 8})
    for _ in range(8):
        booster.update()
    leaves = [t["num_leaves"] for t in booster.dump_model()["tree_info"]]
    assert max(leaves[:8]) <= 32 < min(leaves[8:])
    np.testing.assert_allclose(booster.eval_train()[0][2], _loss("regression", y, booster.predict(X)), rtol=1e-6)


def test_training_stops_when_nothing_splits(monkeypatch: pytest.MonkeyPatch) -> None:
    X = np.repeat(np.arange(4.0), 500)[:, None]
    y = X[:, 0] * 2.0
    params = _params("regression", learning_rate=1.0, min_data_in_leaf=5, num_leaves=4, max_depth=3)
    gpu = flc.train(params, flc.Dataset(X, y), num_boost_round=20)
    host = _without_rounds(monkeypatch, params, flc.Dataset(X, y), num_boost_round=20)
    assert gpu.num_trees() == host.num_trees()
    np.testing.assert_allclose(gpu.predict(X), y, atol=1e-5)
