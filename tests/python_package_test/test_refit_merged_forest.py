"""Refit of merged random forests (https://github.com/MechaFauna-ai/Falcata/issues/1463)."""

import os

import numpy as np
import pytest

import falcata as flc
from falcata import DiverseEnsemble, ModelSpec

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(os.environ.get("TASK") != "cuda", reason="needs CUDA")),
]
FOREST = {"boosting": "rf", "bagging_fraction": 0.6, "bagging_freq": 1, "feature_fraction": 0.8}
OBJECTIVES = [
    "regression", "regression_l1", "huber", "quantile", "poisson", "gamma", "tweedie", "mape", "binary", "cross_entropy",
    "multiclass", "multiclassova",
]  # fmt: skip
CLASSES = {"multiclass": 3, "multiclassova": 3}


def _data(objective, seed=0, n=600, shift=0.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    signal = X[:, 0] * X[:, 1] + np.sin(2 * X[:, 2]) + 0.3 * rng.normal(size=n) + shift
    if objective in CLASSES:
        return X, np.digitize(signal, [-0.5, 0.7])
    if objective in ("binary", "cross_entropy"):
        return X, (signal > 0).astype(int)
    return X, np.exp(0.3 * signal) if objective in ("poisson", "gamma", "tweedie") else signal + 5


def _params(objective, device="cpu", **extra):
    params = {"objective": objective, "num_leaves": 15, "verbosity": -1, "device_type": device, "num_threads": 2}
    if device == "cuda":
        params["deterministic"] = True
    if objective in CLASSES:
        params["num_class"] = CLASSES[objective]
    return {**params, **extra}


def _forest(objective, rounds=10, device="cpu", **extra):
    return flc.train(_params(objective, device, **FOREST, **extra), flc.Dataset(*_data(objective)), rounds)


def _raw(booster, X):
    """Raw scores on the scale of the predictions: an unmerged forest returns the sum of its trees."""
    raw = booster.predict(X, raw_score=True)
    return raw / booster.current_iteration() if "\naverage_output\n" in booster.model_to_string() else raw


def _assert_same(a, b, X, rtol=1e-6):
    np.testing.assert_allclose(_raw(a, X), _raw(b, X), rtol=rtol, atol=rtol)
    np.testing.assert_allclose(a.predict(X), b.predict(X), rtol=rtol, atol=rtol)
    offset = np.linspace(-0.2, 0.3, len(X))
    np.testing.assert_allclose(a.predict(X, offset=offset), b.predict(X, offset=offset), rtol=rtol, atol=rtol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_refit_of_merged_forests_merges_the_refitted_forests(objective, device):
    forests = [_forest(objective, 10, device, seed=1), _forest(objective, 7, device, seed=2)]
    X, y = _data(objective, seed=5, shift=0.4)
    n_class = CLASSES.get(objective, 1)
    for members, weights, intercept in ((forests[:1], [1.0], 0.0), (forests, [0.3, 0.9], 0.05)):
        options = {"class_intercepts": [intercept] * n_class} if n_class > 1 else {"intercept": intercept}
        merged = flc.merge_boosters(members, weights=weights, **options)
        before = merged.model_to_string()
        for decay_rate in (0.0, 0.5, 0.9, 1.0):
            refitted = merged.refit(X, y, decay_rate=decay_rate)
            parts = [m.refit(X, y, decay_rate=decay_rate) for m in members]
            _assert_same(refitted, flc.merge_boosters(parts, weights=weights, **options), X)
            if decay_rate == 1.0:
                np.testing.assert_array_equal(refitted.predict(X), merged.predict(X))
            np.testing.assert_allclose(
                refitted.predict(X, pred_contrib=True).reshape(len(X), n_class, -1).sum(axis=2).squeeze(),
                refitted.predict(X, raw_score=True), rtol=1e-6, atol=1e-6,
            )  # fmt: skip
        assert merged.model_to_string() == before


@pytest.mark.parametrize("device", DEVICES)
def test_refit_many_and_a_second_refit(device):
    merged = flc.merge_boosters(
        [_forest("regression", 6, device), _forest("regression", 9, device, seed=3)], weights=[0.5, 0.5]
    )
    X, y = _data("regression", seed=5, shift=2.0)
    targets = np.stack([y, 2 * y + 1], axis=1)
    many = merged.refit_many(X, targets, decay_rate=0.3)
    for t, booster in enumerate(many):
        single = merged.refit(X, targets[:, t], decay_rate=0.3)
        _assert_same(booster, single, X)
        again = booster.refit(X, targets[:, t], decay_rate=0.0)
        _assert_same(again, merged.refit(X, targets[:, t], decay_rate=0.0), X)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("extra", [{"rf_breiman_leaves": True}, {"linear_tree": True}, {"extra_trees": True}])
def test_refit_with_options_of_the_forest(extra, device):
    if "linear_tree" in extra and device == "cuda":
        pytest.skip("CUDA linear_tree RF is unsupported")
    objective = "regression" if "linear_tree" in extra else "binary"
    forest = _forest(objective, 8, device, **extra)
    X, y = _data(objective, seed=5, shift=0.4)
    merged = flc.merge_boosters([forest], weights=[0.7], intercept=0.2)
    for decay_rate in (0.0, 0.6, 1.0):
        expected = flc.merge_boosters([forest.refit(X, y, decay_rate=decay_rate)], weights=[0.7], intercept=0.2)
        _assert_same(merged.refit(X, y, decay_rate=decay_rate), expected, X)


def test_every_copy_of_a_merged_forest_refits_like_it(tmp_path):
    forests = [_forest("binary", 6), _forest("binary", 4, seed=3)]
    merged = flc.merge_boosters(forests, weights=[0.4, 0.8], intercept=0.1)
    X, y = _data("binary", seed=5, shift=0.4)
    expected = merged.refit(X, y, decay_rate=0.2)
    merged.save_model(tmp_path / "m.txt")
    merged.save_model(tmp_path / "m.falb")
    nested = flc.merge_boosters([merged], weights=[1.0])
    shuffled = flc.Booster(model_str=merged.model_to_string()).shuffle_models()
    copies = [flc.Booster(model_file=str(tmp_path / f)) for f in ("m.txt", "m.falb")]
    for copy in [*copies, nested, shuffled, merged.__deepcopy__({})]:
        _assert_same(copy.refit(X, y, decay_rate=0.2), expected, X)
        _assert_same(copy.refit(X, y, decay_rate=1.0), merged, X)
    # a slice keeps the scales of its trees
    part = flc.Booster(model_str=merged.model_to_string(start_iteration=6))
    parts = flc.merge_boosters([forests[1]], weights=[0.8])
    _assert_same(part.refit(X, y, decay_rate=0.2), parts.refit(X, y, decay_rate=0.2), X)
    # merging merged models adds their weights and intercepts
    both = flc.merge_boosters([merged, forests[0]], weights=[0.5, 2.0], intercept=-0.3)
    flat = flc.merge_boosters([*forests, forests[0]], weights=[0.2, 0.4, 2.0], intercept=-0.25)
    _assert_same(both.refit(X, y, decay_rate=0.2), flat.refit(X, y, decay_rate=0.2), X)


@pytest.mark.parametrize("order", [("rf", "gbdt"), ("gbdt", "rf")])
def test_forests_merged_with_other_families_refit_as_a_boosted_model(order):
    X, y = _data("regression")
    members = {"rf": _forest("regression", 20), "gbdt": flc.train(_params("regression"), flc.Dataset(X, y), 20)}
    merged = flc.merge_boosters([members[name] for name in order], weights=[0.5, 0.5])
    assert merged.params["boosting"] == "gbdt"
    assert "merged_forest" not in merged.model_to_string()
    np.testing.assert_array_equal(merged.refit(X, y, decay_rate=1.0).predict(X), merged.predict(X))
    rmse = np.sqrt(np.mean((merged.predict(X) - y) ** 2))
    for decay_rate in (0.0, 0.5, 0.9):
        refitted = merged.refit(X, y, decay_rate=decay_rate).predict(X)
        assert np.sqrt(np.mean((refitted - y) ** 2)) < 1.3 * rmse


def test_a_boosted_member_without_weight_does_not_count():
    X, y = _data("regression", seed=5, shift=0.4)
    forest, boosted = _forest("regression"), flc.train(_params("regression"), flc.Dataset(X, y), 5)
    merged = flc.merge_boosters([boosted, forest], weights=[0.0, 0.8])
    assert merged.params["boosting"] == "rf"
    expected = flc.merge_boosters([forest.refit(X, y, decay_rate=0.2)], weights=[0.8])
    _assert_same(merged.refit(X, y, decay_rate=0.2), expected, X)


def test_boosting_continues_from_merged_forests():
    X, y = _data("regression")
    merged = flc.merge_boosters([_forest("regression")], weights=[1.0])
    continued = flc.train(_params("regression"), flc.Dataset(X, y), 5, init_model=merged)
    assert "merged_forest" not in continued.model_to_string()
    np.testing.assert_allclose(continued.predict(X, num_iteration=10), merged.predict(X), rtol=1e-12)
    assert np.mean((continued.predict(X) - y) ** 2) < np.mean((merged.predict(X) - y) ** 2)


def _as_saved_before_1_5_0(booster):
    lines = booster.model_to_string().split("\n")
    return flc.Booster(model_str="\n".join(line for line in lines if not line.startswith("merged_forest=")))


def test_models_merged_by_earlier_versions(tmp_path):
    forests = [_forest("regression", 7), _forest("regression", 7, seed=3)]
    X, y = _data("regression", seed=5, shift=0.4)
    # the average of forests of one size can be recognized
    for members in (forests[:1], forests):
        merged = flc.merge_boosters(members, weights=[1 / len(members)] * len(members))
        old = _as_saved_before_1_5_0(merged)
        expected = merged.refit(X, y, decay_rate=0.2)
        _assert_same(old.refit(X, y, decay_rate=0.2), expected, X, rtol=1e-5)
        old.save_model(tmp_path / "old.falb")
        for copy in (flc.merge_boosters([old], weights=[1.0]), flc.Booster(model_file=str(tmp_path / "old.falb"))):
            _assert_same(copy.refit(X, y, decay_rate=0.2), expected, X, rtol=1e-5)
        _assert_same(old.refit(X, y, decay_rate=1.0).refit(X, y, decay_rate=0.2), expected, X, rtol=1e-5)
    one_round = _forest("regression", 1)
    for merged in (
        flc.merge_boosters(forests, weights=[0.3, 0.9]),
        flc.merge_boosters(forests, weights=[0.5, 0.5], intercept=0.5),
        flc.merge_boosters([one_round], weights=[1.0], intercept=0.5),
    ):
        old = _as_saved_before_1_5_0(merged)
        np.testing.assert_array_equal(old.predict(X), merged.predict(X))
        for unknown in (old, flc.merge_boosters([old, forests[0]], weights=[1.0, 0.0])):
            np.testing.assert_array_equal(unknown.refit(X, y, decay_rate=1.0).predict(X), merged.predict(X))
            with pytest.raises(flc.basic.FalcataError, match="Merge the forests again"):
                unknown.refit(X, y, decay_rate=0.9)


def test_no_averaged_tree_is_added_to_merged_forests():
    X, y = _data("regression")
    refitted = flc.merge_boosters([_forest("regression")], weights=[1.0]).refit(X, y)
    with pytest.raises(flc.basic.FalcataError, match="Cannot train more trees with boosting=rf"):
        refitted.update()


@pytest.mark.parametrize(
    "entry", ["1:2", "0:1:0", "x:1:0", "10:nan:0", "10:0:0", "10:1:inf", "2147483647:1:0", "9:1:0", "11:1:0"]
)
def test_a_corrupt_entry_is_an_error(entry):
    text = flc.merge_boosters([_forest("regression")], weights=[1.0]).model_to_string()
    line = next(line for line in text.split("\n") if line.startswith("merged_forest="))
    with pytest.raises(flc.basic.FalcataError, match="invalid merged_forest entry"):
        flc.Booster(model_str=text.replace(line, f"merged_forest={entry}"))
    with pytest.raises(flc.basic.FalcataError, match="invalid merged_forest entry"):
        flc.Booster(model_str=text.replace(line, f"average_output\n{line}"))


@pytest.mark.parametrize("device", DEVICES)
def test_intercept_only_and_negative_weight_forest_merges(device):
    forests = [_forest("regression", 6, device, seed=1), _forest("regression", 4, device, seed=2)]
    X, y = _data("regression", seed=5, shift=0.5)
    # All-zero weights (intercept-only constant forest merge) must refit cleanly for all decay rates.
    const_merged = flc.merge_boosters(forests[:1], weights=[0.0], intercept=3.5)
    for decay_rate in (0.0, 0.5, 1.0):
        refitted = const_merged.refit(X, y, decay_rate=decay_rate)
        expected_val = decay_rate * 3.5 + (1.0 - decay_rate) * float(np.mean(y))
        np.testing.assert_allclose(refitted.predict(X), expected_val, rtol=1e-6, atol=1e-6)
    # Negative weights preserve exact refit equivalence.
    neg_merged = flc.merge_boosters(forests, weights=[1.2, -0.3], intercept=0.1)
    for decay_rate in (0.0, 0.4, 1.0):
        parts = [m.refit(X, y, decay_rate=decay_rate) for m in forests]
        expected = flc.merge_boosters(parts, weights=[1.2, -0.3], intercept=0.1)
        _assert_same(neg_merged.refit(X, y, decay_rate=decay_rate), expected, X)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("order", [("rf", "gbdt"), ("gbdt", "rf")])
def test_mixed_poisson_large_labels_refit_stays_finite(order, device):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(500, 5))
    y = np.full(500, 10000.0) * np.exp(0.1 * X[:, 0])
    members = {
        "rf": flc.train(_params("poisson", device, **FOREST), flc.Dataset(X, y), 10),
        "gbdt": flc.train(_params("poisson", device), flc.Dataset(X, y), 10),
    }
    merged = flc.merge_boosters([members[name] for name in order], weights=[0.5, 0.5])
    for decay_rate in (0.0, 0.5, 1.0):
        pred = merged.refit(X, y, decay_rate=decay_rate).predict(X)
        assert np.isfinite(pred).all()
        assert (pred > 0).all()
        if decay_rate in (0.0, 1.0):
            assert np.median(pred) == pytest.approx(np.median(y), rel=0.25)


@pytest.mark.parametrize("device", DEVICES)
def test_eval_train_and_valid_scores_after_refit_of_merged_forest(device):
    forest = _forest("regression", 8, device)
    X, y = _data("regression", seed=5, shift=0.5)
    X_val, y_val = _data("regression", seed=6, shift=0.5)
    merged = flc.merge_boosters([forest], weights=[0.8], intercept=0.2)
    refitted = merged.refit(X, y, decay_rate=0.3, dataset_params={"metric": "l2"})
    train_l2 = refitted.eval_train()[0][2]
    expected_train_l2 = float(np.mean((refitted.predict(X) - y) ** 2))
    assert train_l2 == pytest.approx(expected_train_l2, rel=1e-5)
    refitted.add_valid(
        flc.Dataset(X_val, y_val, reference=refitted.train_set),
        "val",
    )
    val_l2 = refitted.eval_valid()[0][2]
    expected_val_l2 = float(np.mean((refitted.predict(X_val) - y_val) ** 2))
    # X and X_val were binned independently of the forest's original training data, so
    # binned Dataset scoring matches raw-float predict within bin quantization tolerance.
    assert val_l2 == pytest.approx(expected_val_l2, rel=1e-2)


def test_strided_forests_do_not_gain_merged_forest_on_reload():
    forests = [_forest("regression", 5, seed=1), _forest("regression", 5, seed=2)]
    strided = flc.merge_boosters(forests, strided_members=True)
    text1 = strided.model_to_string()
    assert "merged_forest=" not in text1
    reloaded = flc.Booster(model_str=text1)
    assert "merged_forest=" not in reloaded.model_to_string()


def test_diverse_ensemble_to_booster_refit_regression_and_multiclass():
    X, y_reg = _data("regression")
    for specs in (
        [ModelSpec("rf0", {**FOREST, "num_leaves": 15})],
        [ModelSpec("rf0", {**FOREST, "num_leaves": 15}), ModelSpec("gbdt0", {"num_leaves": 15})],
    ):
        ens = DiverseEnsemble(
            specs=specs,
            task="regression",
            device_type="cpu",
            nfold=3,
            num_boost_round=15,
            seed=0,
            include_oblique=False,
            feature_interactions=False,
            groupby_aggs=False,
            rff_kernel=False,
            neural_tabular=False,
            base_params={"num_threads": 2, "verbosity": -1},
        ).fit(X, y_reg)
        bst = ens.to_booster()
        rmse0 = float(np.sqrt(np.mean((bst.predict(X) - y_reg) ** 2)))
        np.testing.assert_allclose(
            bst.refit(X, y_reg, decay_rate=1.0).predict(X), bst.predict(X), rtol=1e-12, atol=1e-12
        )
        rmse09 = float(np.sqrt(np.mean((bst.refit(X, y_reg, decay_rate=0.9).predict(X) - y_reg) ** 2)))
        assert rmse09 < 1.2 * rmse0
