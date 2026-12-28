# coding: utf-8
"""Multiclass ensembles of random forests (class shares) and other families (softmax margins)."""

import itertools
import os
import pickle

import numpy as np
import pytest

import falcata as flc
from falcata import DiverseEnsemble, ModelSpec

skip_unless_cuda = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA tests require TASK=cuda")
DEVICES = ["cpu", pytest.param("cuda", marks=skip_unless_cuda)]

FAMILIES = {
    "rf": {"boosting": "rf", "num_leaves": 31, "bagging_fraction": 0.6, "bagging_freq": 1, "feature_fraction": 0.7},
    "gbdt": {"num_leaves": 7, "learning_rate": 0.1},
    "dart": {"boosting": "dart", "num_leaves": 7, "learning_rate": 0.1},
}


def _data(n_classes=3, n=900):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 5)).astype(np.float32)
    signal = X[:, 0] * X[:, 1] + np.sin(2 * X[:, 2]) + 0.5 * rng.normal(size=n)
    y = np.digitize(signal, np.quantile(signal, np.arange(1, n_classes) / n_classes))
    return X, y


def _fit(names, device="cpu", X=None, y=None, **kwargs):
    if X is None:
        X, y = _data()
    options = {
        "nfold": 3,
        "num_boost_round": 25,
        "early_stopping_rounds": 0,
        "seed": 1,
        "include_oblique": False,
        "feature_interactions": False,
        "groupby_aggs": False,
        "rff_kernel": False,
        "neural_tabular": False,
        **kwargs,
    }
    specs = [ModelSpec(f"{name}{i}", FAMILIES[name]) for i, name in enumerate(names)]
    return DiverseEnsemble(specs=specs, task="multiclass", device_type=device, **options).fit(X, y)


def _softmax(raw):
    z = np.exp(raw - raw.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def _logloss(y, p):
    return -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-15, None)))


def _family_raw(ens, idx, X):
    """Average raw output of the fold models of one family; for a forest, its average class shares."""
    out = 0.0
    for booster in ens.family_boosters_[idx]:
        n_iter = booster.best_iteration if booster.best_iteration > 0 else booster.current_iteration()
        raw = booster.predict(X, raw_score=True, num_iteration=n_iter)
        if ens.specs_[idx].params.get("boosting") == "rf" and not np.allclose(raw.sum(axis=1), 1, atol=0.2):
            raw = raw / n_iter
        out = out + raw / len(ens.family_boosters_[idx])
    return out


def _reference(ens, X):
    raw = ens.class_intercepts_[None, :] + sum(
        w * _family_raw(ens, i, X) for i, w in enumerate(ens.selection_.weights) if w > 0
    )
    return raw, _softmax(raw)


def _assert_all_paths_agree(ens, X, tmp_path, device="cpu", rtol=1e-6):
    raw, proba = _reference(ens, X)

    def check(predict):
        np.testing.assert_allclose(predict(X), proba, rtol=rtol, atol=rtol)
        np.testing.assert_allclose(predict(X, raw_score=True), raw, rtol=rtol, atol=rtol)
        np.testing.assert_allclose(predict(X[:1]), proba[:1], rtol=rtol, atol=rtol)

    check(ens.predict)
    np.testing.assert_allclose(ens.predict_proba(X), proba, rtol=rtol, atol=rtol)
    np.testing.assert_array_equal(ens.predict_classes(X), proba.argmax(axis=1))
    booster = ens.to_booster()
    assert "class_share" not in booster.model_to_string()
    check(booster.predict)
    check(pickle.loads(pickle.dumps(ens)).predict)
    check(flc.Booster(model_str=booster.model_to_string()).predict)
    booster.save_model(str(tmp_path / "blend.falb"))
    check(flc.Booster(model_file=str(tmp_path / "blend.falb")).predict)
    if device == "cuda":
        np.testing.assert_allclose(booster.predict(X, device="cuda"), proba, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(booster.predict(X, device="cuda", raw_score=True), raw, rtol=1e-5, atol=1e-5)
    ens.compress("auto")
    np.testing.assert_allclose(ens.predict(X), proba, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ens.predict(X, raw_score=True), raw, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("selector", ["nn_logistic", "nn_logistic_simplex"])
@pytest.mark.parametrize("names", [("rf", "gbdt"), ("gbdt", "rf"), ("rf", "dart"), ("dart", "gbdt", "rf")])
def test_every_way_to_predict_is_the_softmax_that_was_selected(names, selector, device, tmp_path):
    X, y = _data()
    ens = _fit(names, device, X, y, selector=selector)
    assert ens.selection_.oof_metric == pytest.approx(
        _logloss(y, _softmax(ens.class_intercepts_ + np.tensordot(ens.oof_raw_, ens.selection_.weights, (1, 0)))),
        rel=0.05,
    )
    # the out-of-fold matrix that was scored holds the raw outputs of the fold models
    for i in range(len(names)):
        for fold, booster in enumerate(ens.family_boosters_[i]):
            rows = ens.fold_ids_ == fold
            single = flc.merge_boosters([booster], weights=[1.0], forest_shares_as_margins=True)
            np.testing.assert_allclose(
                single.predict(X[rows], raw_score=True), ens.oof_raw_[rows, i], rtol=1e-5, atol=1e-5
            )
    _assert_all_paths_agree(ens, X, tmp_path, device)


@pytest.mark.parametrize("names", [("rf", "gbdt"), ("gbdt", "rf")])
def test_a_selection_that_keeps_only_forests_still_predicts_a_softmax(names, tmp_path):
    X, y = _data()
    ens = _fit(names, X=X, y=y)
    forest = names.index("rf")
    # give the selector a useless other family
    ens.oof_raw_[:, 1 - forest, :] = np.random.default_rng(0).normal(size=(len(y), 3))
    for method in ("nn_logistic_simplex", "nn_logistic"):
        ens.select(method)
        weights = ens.selection_.weights.copy()
        if weights[1 - forest] == 0.0:
            break
    assert weights[forest] > 0.0
    assert weights[1 - forest] == 0.0
    _assert_all_paths_agree(ens, X, tmp_path)


def test_select_can_be_called_again(tmp_path):
    X, y = _data()
    ens = _fit(("rf", "gbdt", "dart"), X=X, y=y, selector="nn_logistic")
    first = ens.predict(X)
    ens.compress("auto")
    ens.select("nn_logistic_simplex")
    _assert_all_paths_agree(ens, X, tmp_path)
    ens.select("nn_logistic")
    np.testing.assert_array_equal(ens.predict(X), first)


def test_early_stopping_and_by_family_folds(tmp_path):
    X, y = _data()
    ens = _fit(("gbdt", "rf"), X=X, y=y, num_boost_round=80, early_stopping_rounds=5)
    assert any(b.best_iteration < 80 for b in ens.family_boosters_[0])
    _assert_all_paths_agree(ens, X, tmp_path)


@pytest.mark.parametrize("others", [{"rff_kernel": True}, {"neural_tabular": True}])
def test_forests_next_to_members_that_are_not_trees(others):
    X, y = _data()
    ens = _fit(("rf", "gbdt"), X=X, y=y, **others)
    assert len(ens.specs_) > 2
    proba = ens.predict_proba(X)
    np.testing.assert_allclose(proba, _softmax(ens.predict(X, raw_score=True)), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ens.to_booster().predict(X), proba, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pickle.loads(pickle.dumps(ens)).predict_proba(X), proba, rtol=1e-6, atol=1e-6)
    ens.compress("auto")
    np.testing.assert_allclose(ens.predict_proba(X), proba, rtol=1e-5, atol=1e-5)


def test_forests_alone_keep_normalizing_their_shares():
    X, y = _data()
    ens = _fit(("rf", "rf"), X=X, y=y)
    booster = ens.to_booster()
    assert "class_share" in booster.model_to_string()
    shares = np.clip(ens.predict(X, raw_score=True), 0, None)
    np.testing.assert_allclose(ens.predict_proba(X), shares / shares.sum(axis=1, keepdims=True), rtol=1e-6)


@pytest.mark.parametrize("names", [("rf", "gbdt"), ("rf", "rf")])
def test_forests_that_take_boosting_from_the_base_parameters(names, tmp_path):
    X, y = _data()
    base = FAMILIES["rf"]
    specs = [ModelSpec(f"m{i}", {"boosting": None if name == "rf" else "gbdt"}) for i, name in enumerate(names)]
    options = {"include_oblique": False, "feature_interactions": False, "rff_kernel": False, "neural_tabular": False}
    ens = DiverseEnsemble(
        specs=specs, task="multiclass", base_params=base, nfold=3, num_boost_round=10, device_type="cpu", **options
    ).fit(X, y)
    assert ("class_share" in ens.to_booster().model_to_string()) == (names == ("rf", "rf"))


def test_the_merged_model_can_be_refit():
    X, y = _data()
    for names in (("rf", "gbdt"), ("gbdt", "rf")):
        booster = _fit(names, X=X, y=y).to_booster()
        for model in (booster, flc.Booster(model_str=booster.model_to_string())):
            proba = model.refit(X, y).predict(X)
            np.testing.assert_allclose(proba.sum(axis=1), 1, rtol=1e-6)
            assert _logloss(y, proba) < np.log(3)


def test_merge_boosters_refuses_the_mix_unless_asked():
    X, y = _data()
    boosters = []
    for name in ("rf", "gbdt"):
        params = {"objective": "multiclass", "num_class": 3, "verbosity": -1, "device_type": "cpu", **FAMILIES[name]}
        boosters.append(flc.train(params, flc.Dataset(X, y), 12))
    raws = [b.predict(X, raw_score=True) for b in boosters]
    if not np.allclose(raws[0].sum(axis=1), 1, atol=0.2):
        raws[0] = raws[0] / 12
    for order in itertools.permutations(range(2)):
        members = [boosters[i] for i in order]
        weights = [(3.0, 0.7)[i] for i in order]
        with pytest.raises(flc.basic.FalcataError, match="class_share"):
            flc.merge_boosters(members, weights=weights)
        merged = flc.merge_boosters(
            members, weights=weights, class_intercepts=[0.1, -0.2, 0.3], forest_shares_as_margins=True
        )
        raw = 3.0 * raws[0] + 0.7 * raws[1] + np.array([0.1, -0.2, 0.3])
        np.testing.assert_allclose(merged.predict(X), _softmax(raw), rtol=1e-6)
    # also without intercepts, and for forests only
    alone = flc.merge_boosters([boosters[0]], weights=[3.0], forest_shares_as_margins=True)
    np.testing.assert_allclose(alone.predict(X), _softmax(3.0 * raws[0]), rtol=1e-6)
    for bad in ({"strided_members": True}, {"intercept": 1.0}):
        with pytest.raises(ValueError, match="forest_shares_as_margins"):
            flc.merge_boosters(boosters, forest_shares_as_margins=True, **bad)
    params = {"objective": "multiclassova", "num_class": 3, "verbosity": -1, "device_type": "cpu"}
    ova = flc.train(params, flc.Dataset(X, y), 3)
    with pytest.raises(flc.basic.FalcataError, match="objective=multiclass"):
        flc.merge_boosters([ova], forest_shares_as_margins=True)


def test_ensembles_without_a_selected_forest_merge_as_usual():
    pd = pytest.importorskip("pandas")
    X, y = _data()
    # Interval categories cannot be written to a model file, which fit must not need
    frame = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    frame["binned"] = pd.cut(frame["f0"], 5)
    assert _fit(["gbdt"], X=frame, y=y).predict_proba(frame).shape == (len(y), 3)
    # a forest without weight must not stand in the way of a multiclassova family
    specs = [
        ModelSpec("ova", {"objective": "multiclassova", "num_leaves": 7}),
        ModelSpec("rf", {**FAMILIES["rf"], "num_leaves": 2}),
    ]
    options = {"include_oblique": False, "feature_interactions": False, "groupby_aggs": False, "rff_kernel": False}
    ens = DiverseEnsemble(
        specs=specs, task="multiclass", device_type="cpu", nfold=3, num_boost_round=25, neural_tabular=False, **options
    ).fit(X, y)
    assert ens.selection_.weights[1] == 0
    assert _logloss(y, ens.predict_proba(X)) < np.log(3)
