# coding: utf-8
"""Boosting rounds that stay on the GPU (MetalRoundTrainer), against the path that computes gradients on the host."""

from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _has_metal_predictor
from falcata.ensemble import _POLICY_ALL, _run_ensemble_train_cuda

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


BAGS = [
    {"bagging_fraction": 0.632, "bagging_freq": 1},
    {"bagging_fraction": 0.5, "bagging_freq": 3, "bagging_seed": 11},
    {"bagging_fraction": 0.8, "bagging_freq": 2, "feature_fraction": 0.6, "max_depth": -1, "num_leaves": 40},
]


def _assert_rounds(capfd: pytest.CaptureFixture) -> None:
    captured = capfd.readouterr()
    assert (captured.out + captured.err).count("Boosting rounds run on the GPU") == 1


@pytest.mark.parametrize("n", [1024, 9000, 20481])
@pytest.mark.parametrize("bag", BAGS)
def test_bagging_draws_the_rows_of_the_host(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture, bag: Dict[str, Any], n: int
) -> None:
    X, y = _data("regression", n=n)
    params = _params("regression", verbosity=2, **bag)
    gpu = flc.train(params, flc.Dataset(X, y), num_boost_round=ROUNDS)
    host = _without_rounds(monkeypatch, params, flc.Dataset(X, y), num_boost_round=ROUNDS)
    _assert_rounds(capfd)
    counts = [[t["tree_structure"].get("internal_count") for t in b.dump_model()["tree_info"]] for b in (gpu, host)]
    assert counts[0] == counts[1]
    np.testing.assert_allclose(gpu.predict(X), host.predict(X), rtol=0, atol=1e-12)


def test_balanced_bagging_draws_the_rows_of_the_host(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture
) -> None:
    X, y = _data("binary")
    bag = {"pos_bagging_fraction": 0.9, "neg_bagging_fraction": 0.3, "bagging_freq": 2}
    params = _params("binary", verbosity=2, **bag)
    gpu = flc.train(params, flc.Dataset(X, y), num_boost_round=ROUNDS)
    host = _without_rounds(monkeypatch, params, flc.Dataset(X, y), num_boost_round=ROUNDS)
    _assert_rounds(capfd)
    counts = [[t["tree_structure"]["internal_count"] for t in b.dump_model()["tree_info"]] for b in (gpu, host)]
    assert counts[0] == counts[1]
    np.testing.assert_allclose(_loss("binary", y, gpu.predict(X)), _loss("binary", y, host.predict(X)), rtol=2e-3)


def test_bagging_survives_leaving_the_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rounds on the host in the middle of a bag's life, a rollback and a new learning rate."""
    X, y = _data("regression")
    boosters = []
    for host_only in (False, True):
        booster = flc.Booster(_params("regression", bagging_fraction=0.6, bagging_freq=4), flc.Dataset(X, y))
        for i in range(30):
            with monkeypatch.context() as m:
                if host_only or 9 <= i < 12 or i == 22:
                    m.setenv("FALCATA_METAL_GPU_ROUNDS", "0")
                booster.update()
            if i == 14:
                booster.rollback_one_iter()
                booster.rollback_one_iter()
            if i == 18:
                booster.reset_parameter({"learning_rate": 0.05})
            if i == 25:
                booster.reset_parameter({"bagging_fraction": 0.7})
        boosters.append(booster)
    np.testing.assert_allclose(boosters[0].predict(X), boosters[1].predict(X), rtol=0, atol=1e-12)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_goss_rounds(monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture, objective: str) -> None:
    X, y = _data(objective, n=30000)
    Xv, yv = _data(objective, n=10000, seed=5)
    params = _params(objective, verbosity=2, data_sample_strategy="goss", top_rate=0.2, other_rate=0.1)
    gpu = flc.train(params, flc.Dataset(X, y), num_boost_round=40)
    again = flc.train({**params, "num_threads": 3, "verbosity": -1}, flc.Dataset(X, y), num_boost_round=40)
    host = _without_rounds(monkeypatch, params, flc.Dataset(X, y), num_boost_round=40)
    _assert_rounds(capfd)
    np.testing.assert_array_equal(gpu.predict(Xv), again.predict(Xv))
    used = [t["tree_structure"]["internal_count"] / len(y) for t in gpu.dump_model()["tree_info"]]
    per_round = len(used) // 40
    assert min(used[: 10 * per_round]) == 1.0  # the first 1 / learning_rate rounds use every row
    np.testing.assert_allclose(used[10 * per_round :], 0.3, atol=0.01)
    # The two draw different rows
    np.testing.assert_allclose(_loss(objective, yv, gpu.predict(Xv)), _loss(objective, yv, host.predict(Xv)), rtol=0.05)


@pytest.mark.parametrize("sampling", [BAGS[0], {"data_sample_strategy": "goss"}])
def test_training_scores_with_sampling_match_the_model(sampling: Dict[str, Any]) -> None:
    X, y = _data("multiclass")
    booster = flc.Booster(_params("multiclass", **sampling), flc.Dataset(X, y))
    for _ in range(ROUNDS):
        booster.update()
    np.testing.assert_allclose(booster.eval_train()[0][2], _loss("multiclass", y, booster.predict(X)), rtol=1e-6)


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


def test_custom_objective_while_rounds_are_queued(monkeypatch: pytest.MonkeyPatch) -> None:
    X, y = _data("regression")
    boosters = []
    for env in ("1", "0"):
        monkeypatch.setenv("FALCATA_METAL_GPU_ROUNDS", env)
        booster = flc.Booster(_params("regression", feature_fraction=0.7), flc.Dataset(X, y))
        for i in range(20):
            if i >= 8:  # a Booster that was given a custom objective keeps to it
                booster.update(fobj=lambda score, data: (0.5 * (score - data.get_label()), np.ones(len(score))))
            else:
                booster.update()
        boosters.append(booster)
    np.testing.assert_allclose(boosters[0].predict(X), boosters[1].predict(X), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        ({"objective": "l1"}, "fits its leaf values again"),
        ({"boosting": "dart"}, "the boosting type"),
        ({"feature_fraction_bylevel": 0.5}, "the tree growth settings"),
        ({"bagging_fraction": 0.5, "bagging_freq": 1}, None),
        ({"boosting": "rf", "bagging_fraction": 0.5, "bagging_freq": 1}, None),
    ],
)
def test_one_warning_when_gradients_stay_on_the_host(
    capfd: pytest.CaptureFixture, extra: Dict[str, Any], reason: Any
) -> None:
    X, y = _data("regression")
    flc.train({**_params("regression"), "verbosity": 0, **extra}, flc.Dataset(X, y), num_boost_round=5)
    captured = capfd.readouterr()
    lines = [x for x in (captured.out + captured.err).splitlines() if "computed on the CPU between trees" in x]
    assert len(lines) == (reason is not None)
    assert reason is None or reason in lines[0]


def _root_counts(booster: flc.Booster) -> List[int]:
    return [t["tree_structure"].get("internal_count") for t in booster.dump_model()["tree_info"]]


def _gpu_and_host(monkeypatch: pytest.MonkeyPatch, run: Any) -> Tuple[flc.Booster, flc.Booster]:
    boosters = []
    for env in ("1", "0"):
        monkeypatch.setenv("FALCATA_METAL_GPU_ROUNDS", env)
        boosters.append(run())
    return boosters[0], boosters[1]


@pytest.mark.parametrize("change", [{"bagging_freq": 0}, {"bagging_fraction": 1.0}, {"bagging_seed": 9}])
def test_bagging_settings_change_between_rounds(monkeypatch: pytest.MonkeyPatch, change: Dict[str, Any]) -> None:
    X, y = _data("regression")

    def run() -> flc.Booster:
        booster = flc.Booster(_params("regression", bagging_fraction=0.3, bagging_freq=2), flc.Dataset(X, y))
        for i in range(16):
            if i == 9:
                booster.reset_parameter(change)
            booster.update()
        return booster

    gpu, host = _gpu_and_host(monkeypatch, run)
    assert _root_counts(gpu) == _root_counts(host)
    np.testing.assert_allclose(gpu.predict(X), host.predict(X), rtol=0, atol=1e-12)


def test_row_multiplicities_after_bagged_rounds(monkeypatch: pytest.MonkeyPatch) -> None:
    X, y = _data("regression")
    mult = (np.random.default_rng(0).random(len(y)) < 0.5).astype(np.uint8)

    def run() -> flc.Booster:
        booster = flc.Booster(_params("regression", bagging_fraction=0.6, bagging_freq=3), flc.Dataset(X, y))
        for i in range(14):
            if i == 8:
                booster.set_row_mult(mult)
            booster.update()
        return booster

    gpu, host = _gpu_and_host(monkeypatch, run)
    assert _root_counts(gpu) == _root_counts(host)
    np.testing.assert_allclose(gpu.predict(X), host.predict(X), rtol=0, atol=1e-12)


def test_bags_after_rounds_that_found_no_split(monkeypatch: pytest.MonkeyPatch) -> None:
    """An iteration without a split still draws a bag, and does not touch the scores."""
    rng = np.random.default_rng(3)
    X = (rng.random((5000, 40)) < 0.005).astype(np.float64)  # too rare for min_data_in_leaf
    X[:, :4] = rng.standard_normal((5000, 4))
    y = X[:, :4].sum(axis=1)
    params = _params(
        "regression", bagging_fraction=0.6, bagging_freq=1, feature_fraction=0.1, min_data_in_leaf=100, max_depth=3
    )

    def run() -> flc.Booster:
        booster = flc.Booster(params, flc.Dataset(X, y, params={"feature_pre_filter": False}))
        for _ in range(40):
            booster.update()
        return booster

    gpu, host = _gpu_and_host(monkeypatch, run)
    assert 5 < len(_root_counts(gpu)) < 40  # some iterations found nothing
    assert _root_counts(gpu) == _root_counts(host)
    np.testing.assert_allclose(gpu.predict(X), host.predict(X), rtol=0, atol=1e-12)


def test_all_rows_after_a_goss_sample_of_the_host(monkeypatch: pytest.MonkeyPatch) -> None:
    X, y = _data("regression")
    params = _params("regression", learning_rate=0.5, data_sample_strategy="goss", top_rate=0.2, other_rate=0.1)
    booster = flc.Booster(params, flc.Dataset(X, y))
    for i in range(12):
        monkeypatch.setenv("FALCATA_METAL_GPU_ROUNDS", "0" if i < 6 else "1")
        if i == 6:
            booster.reset_parameter({"learning_rate": 0.02})  # GOSS starts at round 50 now
        booster.update()
    assert _root_counts(booster)[6:] == [len(y)] * 6
    np.testing.assert_allclose(booster.eval_train()[0][2], _loss("regression", y, booster.predict(X)), rtol=1e-6)


def test_outliers_are_rounded_as_on_the_host(monkeypatch: pytest.MonkeyPatch) -> None:
    X, y = _data("regression", n=4000)
    y[::400] *= 40
    gpu, host = _gpu_and_host(
        monkeypatch, lambda: flc.train(_params("regression"), flc.Dataset(X, y), num_boost_round=ROUNDS)
    )
    np.testing.assert_allclose(gpu.predict(X), host.predict(X), rtol=0, atol=1e-11)


def test_sampled_features_with_tiled_root_histograms() -> None:
    """extra_trees with feature_fraction on many rows: the root histogram must read the sampled columns."""
    X, y = _data("regression", n=210000, m=40)
    X = np.nan_to_num(X)
    params = _params("regression", extra_trees=True, feature_fraction=0.5, max_depth=-1, num_leaves=31)
    metal = flc.train(params, flc.Dataset(X, y), num_boost_round=12)
    cpu = flc.train({**params, "device_type": "cpu"}, flc.Dataset(X, y), num_boost_round=12)
    np.testing.assert_allclose(
        _loss("regression", y, metal.predict(X)), _loss("regression", y, cpu.predict(X)), rtol=0.1
    )


def test_speculative_trees_do_not_move_later_feature_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    X, y = _data("regression", m=30)

    def run() -> flc.Booster:
        booster = flc.Booster(_params("regression"), flc.Dataset(X, y))
        for i in range(16):
            if i == 9:
                booster.reset_parameter({"feature_fraction_bylevel": 0.4})
            booster.update()
        return booster

    gpu, host = _gpu_and_host(monkeypatch, run)
    np.testing.assert_allclose(gpu.predict(X), host.predict(X), rtol=0, atol=1e-12)


@pytest.mark.parametrize("extra", [{}, {"feature_fraction_bylevel": 0.5}])
def test_splits_that_gain_nothing_are_not_made(extra: Dict[str, Any]) -> None:
    """All rows of a pure node have the same gradient: whatever a split there seems to gain is rounding error."""
    rng = np.random.default_rng(0)
    X = rng.integers(0, 100, (3000, 8)).astype(np.float64)
    for share in (0.07, 0.3, 0.61):
        y = (X[:, 0] < 100 * share).astype(np.float64)
        booster = flc.train(_params("binary", min_data_in_leaf=1, **extra), flc.Dataset(X, y), num_boost_round=1)
        splits = booster.trees_to_dataframe()["split_gain"].dropna()
        assert splits.min() > 1e-6
        assert extra or len(splits) == 1


@pytest.mark.parametrize("seed", range(3))
def test_bagged_trees_that_grow_deeper_than_expected(monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    """Rounds whose trees need more levels than were queued are dropped and grown on the host."""
    X, y = _data("regression", n=6000, seed=seed)

    def run() -> flc.Booster:
        params = _params("regression", max_depth=-1, num_leaves=8, min_data_in_leaf=1)
        booster = flc.Booster({**params, "bagging_fraction": 0.5, "bagging_freq": 1}, flc.Dataset(X, y))
        for i in range(32):
            if i == 20:
                booster.reset_parameter({"num_leaves": 255})
            booster.update()
        return booster

    gpu, host = _gpu_and_host(monkeypatch, run)
    assert _root_counts(gpu) == _root_counts(host)
    assert [t["num_leaves"] for t in gpu.dump_model()["tree_info"]][20:] == [255] * 12
    # Leaves of a few rows have splits that tie exactly, and either may win.
    losses = [_loss("regression", y, b.predict(X)) for b in (gpu, host)]
    np.testing.assert_allclose(losses[0], losses[1], rtol=0.02)


def test_all_classes_get_the_levels_that_they_need(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(1)
    X = rng.standard_normal((40000, 8)).astype(np.float32)
    deep_1 = 2 * np.sin(X[:, 1] * 4) * X[:, 2] + X[:, 3]
    deep_2 = 2 * np.cos(X[:, 2] * 4) * X[:, 4] - X[:, 5]
    y = np.argmax(np.stack([X[:, 0] * 3 - 9, deep_1, deep_2], 1) + rng.gumbel(size=(len(X), 3)) * 0.3, axis=1)
    params = _params("multiclass", max_depth=-1, num_leaves=6, min_sum_hessian_in_leaf=30, min_data_in_leaf=5)

    def run() -> flc.Booster:
        booster = flc.Booster({**params, "num_class": 3}, flc.Dataset(X, y))
        for i in range(63):
            if i == 60:
                booster.reset_parameter({"num_leaves": 127})
            booster.update()
        return booster

    leaves = [[t["num_leaves"] for t in b.dump_model()["tree_info"]][180:] for b in _gpu_and_host(monkeypatch, run)]
    np.testing.assert_allclose(leaves[0], leaves[1], atol=3)


def test_small_goss_samples_do_not_look_like_divergence() -> None:
    X, y = _data("regression", n=20000)
    params = _params(
        "regression", learning_rate=0.01, data_sample_strategy="goss", top_rate=0.005, other_rate=0.005,
        min_data_in_leaf=5,
    )  # fmt: skip
    assert flc.train(params, flc.Dataset(X, y), num_boost_round=135).num_trees() == 135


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


def test_an_outlier_outside_the_bag_is_no_divergence() -> None:
    """The check looks at all rows, so it does not matter when the bag first has the outlier."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((1000, 3))
    y = np.where(X[:, 0] > 0, 1.0, -1.0)
    y[1] = 1e5
    params = _params("regression", boost_from_average=False, learning_rate=1e-8, bagging_fraction=0.5, bagging_freq=1)
    booster = flc.train({**params, "bagging_seed": 3}, flc.Dataset(X, y), num_boost_round=200)
    assert booster.num_trees() == 200


def test_softmax_with_a_large_common_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    X, y = _data("multiclass", n=6000)
    init = np.full((len(y), 4), 1e8)

    def run() -> flc.Booster:
        return flc.train(_params("multiclass"), flc.Dataset(X, y, init_score=init), num_boost_round=20)

    gpu, host = _gpu_and_host(monkeypatch, run)
    np.testing.assert_allclose(gpu.predict(X, raw_score=True), host.predict(X, raw_score=True), atol=0.01)


def test_random_thresholds_after_iterations_without_a_split(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(3)
    X = rng.standard_normal((4096, 1))
    y = X[:, 0] + rng.standard_normal(4096)
    params = _params("regression", extra_trees=True, learning_rate=0.5, bagging_fraction=0.5, bagging_freq=1)
    params.update(min_gain_to_split=3.0, max_depth=4, num_leaves=16, max_bin=7)

    def run() -> flc.Booster:
        booster = flc.Booster(params, flc.Dataset(X, y))
        for _ in range(40):
            booster.update()
        return booster

    gpu, host = _gpu_and_host(monkeypatch, run)
    assert 5 < len(_root_counts(gpu)) < 40
    assert _root_counts(gpu) == _root_counts(host)


def test_forest_samples_features_of_nodes_with_outliers() -> None:
    """Outliers this large need 64-bit histograms, for which the host picks the splits."""
    rng = np.random.default_rng(5)
    X = rng.standard_normal((20000, 10))
    y = X.sum(axis=1)
    y[:2] = 1e13, -1e13
    params = _params("regression", boosting="rf", bagging_fraction=1.0, feature_fraction_bynode=0.3)
    booster = flc.train(params, flc.Dataset(X, y), num_boost_round=8)
    assert len({str(t["tree_structure"]) for t in booster.dump_model()["tree_info"]}) == 8


def test_members_that_sample_nodes_do_not_share_cut_columns() -> None:
    rng = np.random.default_rng(1)
    X = rng.standard_normal((20000, 4))
    y = np.sin(3 * X[:, 0]) + 0.2 * X[:, 1]
    by_node = {"feature_fraction_bynode": 0.5}

    def last_member(overrides: List[Dict[str, Any]]) -> np.ndarray:
        n = len(overrides)
        result = _run_ensemble_train_cuda(
            train_set=flc.Dataset(X, y, params={"max_bin": 1000}),
            base_params=_params("regression", max_bin=1000),
            member_overrides=overrides,
            member_row_policies=[_POLICY_ALL] * n,
            member_fold_ids=[-1] * n,
            member_row_params=[1.0] * n,
            member_row_stochastic=[0] * n,
            member_seeds=[7] * n,
            member_max_iterations=[10] * n,
            fold_ids=None,
            base_row_mult=None,
            shared_feature_sampling=False,
            num_boost_round=10,
            early_stopping_rounds=0,
            early_stopping_mode=0,
            return_oof=False,
            oof_raw_score=True,
            valid_metric_kind=0,
            use_metal=True,
        )
        return result["boosters"][-1].predict(X)

    np.testing.assert_allclose(last_member([{}, by_node]), last_member([by_node]), atol=1e-6)


def test_empty_nan_bin_half_row_tie_metal_cpu_parity() -> None:
    """Weighted NaN-enabled feature whose child has no NaNs must evaluate both directions at half-row ties."""
    X = np.array(
        [[0.0, np.nan]] * 20 + [[1.0, 0.0]] * 2 + [[1.0, 1.0]] * 6 + [[1.0, 2.0]] * 2,
        dtype=np.float64,
    )
    y = np.array([-50.0] * 20 + [10.0] * 2 + [30.0] * 6 + [30.0] * 2, dtype=np.float64)
    w = np.array([1.0] * 20 + [16.0, 16.0] + [92.0 / 6.0] * 6 + [2.0, 2.0], dtype=np.float64)
    common = {
        "objective": "regression",
        "quant_mode": "none",
        "max_depth": 2,
        "num_leaves": 3,
        "min_data_in_leaf": 3,
        "min_data_in_bin": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "lambda_l2": 0.0,
        "learning_rate": 1.0,
        "boost_from_average": False,
        "verbose": -1,
    }
    preds = {}
    for dev in ("cpu", "metal"):
        ds = flc.Dataset(X, label=y, weight=w, params={"min_data_in_bin": 1, "device_type": dev, "verbose": -1})
        bst = flc.train({**common, "device_type": dev}, ds, num_boost_round=1)
        assert bst.dump_model()["tree_info"][0]["num_leaves"] == 3, f"{dev} missed forward half-row tie split"
        preds[dev] = bst.predict(X)
    np.testing.assert_allclose(preds["metal"], preds["cpu"], rtol=1e-5, atol=1e-5)


def test_deep_bagged_parallel_round_build_nodes_parity(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture
) -> None:
    """Deep bagged trees (>256 splits) exercise GPU rounds, parallel round_build_nodes, and terminal scatter skip."""
    X, y = _data("regression", n=12000, m=16, seed=42)
    params = _params(
        "regression",
        max_depth=9,
        num_leaves=512,
        min_data_in_leaf=1,
        bagging_fraction=0.7,
        bagging_freq=1,
        verbosity=2,
    )
    gpu = flc.train(params, flc.Dataset(X, y), num_boost_round=6)
    captured = capfd.readouterr()
    assert "Boosting rounds run on the GPU" in captured.out + captured.err
    host = _without_rounds(monkeypatch, params, flc.Dataset(X, y), num_boost_round=6)
    leaves = [t["num_leaves"] for t in gpu.dump_model()["tree_info"]]
    # Post-initial trees feeding subsequent rounds must exceed 256 splits (>257 leaves).
    assert max(leaves[1:-1]) > 257
    np.testing.assert_allclose(gpu.predict(X), host.predict(X), rtol=0, atol=1e-12)


def test_empty_bins_zero_missing_and_unit_hess_collapse_parity() -> None:
    """Empty bins next to default_bin (missing_mode=0) and empty NaN bin with unit Hessians match CPU."""
    rng = np.random.default_rng(1641)
    n = 4000
    # Discrete columns with empty bins in child leaves: f0/f1 exercise mode=0 (zero_as_missing=True) around
    # default_bin, while f2 exercises mode=1 (NaN missing) whose right-branch leaves contain no NaNs.
    X = np.zeros((n, 4), dtype=np.float64)
    X[:, 0] = rng.choice([-5.0, -2.0, 0.0, 3.0, 7.0], size=n, p=[0.05, 0.05, 0.80, 0.05, 0.05])
    X[:, 1] = rng.choice([-4.0, -1.0, 0.0, 2.0, 6.0], size=n, p=[0.08, 0.07, 0.70, 0.08, 0.07])
    X[:, 2] = np.where(X[:, 0] < 0.0, np.nan, rng.choice([0.0, 1.0, 5.0, 9.0], size=n))
    X[:, 3] = rng.choice([-3.0, -1.0, 1.0, 4.0], size=n)
    y = 3.1 * X[:, 0] - 1.7 * X[:, 1] + np.nan_to_num(X[:, 2]) * 0.53 + 0.19 * X[:, 3] + 0.1 * rng.standard_normal(n)
    for zero_as_missing in (True, False):
        common = {
            "objective": "regression",
            "zero_as_missing": zero_as_missing,
            "max_depth": 5,
            "num_leaves": 32,
            "min_data_in_leaf": 20,
            "min_sum_hessian_in_leaf": 1.0,
            "learning_rate": 0.1,
            "lambda_l2": 1.0,
            "verbosity": -1,
        }
        metal = flc.train({**common, "device_type": "metal"}, flc.Dataset(X, y, params=common), num_boost_round=8)
        cpu = flc.train({**common, "device_type": "cpu"}, flc.Dataset(X, y, params=common), num_boost_round=8)
        np.testing.assert_allclose(metal.predict(X), cpu.predict(X), rtol=1e-5, atol=1e-5)
