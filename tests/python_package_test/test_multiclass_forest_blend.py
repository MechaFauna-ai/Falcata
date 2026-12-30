# coding: utf-8
"""Multiclass ensembles of random forests (class shares) and other families (softmax margins)."""

import ctypes
import itertools
import os
import pickle

import numpy as np
import pytest

import falcata as flc
from falcata import DiverseEnsemble, ModelSpec
from falcata.ensemble import _select_multiclass_weights_or_shares, eval_oof_loss

skip_unless_cuda = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA tests require TASK=cuda")
DEVICES = ["cpu", pytest.param("cuda", marks=skip_unless_cuda)]

FAMILIES = {
    "rf": {"boosting": "rf", "num_leaves": 31, "bagging_fraction": 0.6, "bagging_freq": 1, "feature_fraction": 0.7},
    "rf_deep": {
        "boosting": "rf",
        "num_leaves": 127,
        "min_data_in_leaf": 2,
        "bagging_fraction": 0.6,
        "bagging_freq": 1,
        "feature_fraction_bynode": 0.6,
    },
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


def _normalize(raw):
    shares = np.clip(raw, 0, None)
    total = shares.sum(axis=1, keepdims=True)
    return np.divide(shares, total, out=np.full_like(shares, 1 / raw.shape[1]), where=total > 0)


FORMULAS = {"softmax": _softmax, "class_shares": _normalize}


def _logloss(y, p):
    return -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-15, None)))


def _family_raw(ens, idx, X):
    """Average raw output of the fold models of one family; for a forest, its average class shares."""
    out = 0.0
    for booster in ens.family_boosters_[idx]:
        n_iter = booster.best_iteration if booster.best_iteration > 0 else booster.current_iteration()
        raw = booster.predict(X, raw_score=True, num_iteration=n_iter)
        if booster._outputs_class_shares() and not np.allclose(raw.sum(axis=1), 1, atol=0.2):
            raw = raw / n_iter
        out = out + raw / len(ens.family_boosters_[idx])
    return out


def _reference(ens, X):
    raw = ens.class_intercepts_[None, :] + sum(
        w * _family_raw(ens, i, X) for i, w in enumerate(ens.selection_.weights) if w > 0
    )
    return raw, FORMULAS[ens.multiclass_output_](raw)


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
    assert ("class_share" in booster.model_to_string()) == (ens.multiclass_output_ == "class_shares")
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
    assert ens.multiclass_output_ == "softmax"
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
    assert ens.multiclass_output_ == "softmax"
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


def _force(monkeypatch, output):
    """Make the selector return ``output`` for forests, as if the other formula had lost."""
    scored = _select_multiclass_weights_or_shares

    def select(X, y, **kwargs):
        assert kwargs["forest_shares"]
        gain = 0.999 if output == "class_shares" else -1.0
        result = scored(X, y, **kwargs, min_rel_softmax_gain=gain)
        return result if output == "class_shares" else scored(X, y, **{**kwargs, "forest_shares": False})

    monkeypatch.setattr("falcata.diverse_ensemble._select_multiclass_weights_or_shares", select)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("selector", ["nn_logistic", "nn_logistic_simplex"])
@pytest.mark.parametrize("names", [("rf",), ("rf_deep",), ("rf", "rf_deep")])
def test_forests_alone_predict_the_formula_that_was_scored(names, selector, device, tmp_path):
    X, y = _data(n=1500)
    X, X_test, y, y_test = X[:900], X[900:], y[:900], y[900:]
    ens = _fit(names, device, X, y, selector=selector)
    formula = FORMULAS[ens.multiclass_output_]
    raw = ens.class_intercepts_ + np.tensordot(ens.oof_raw_, ens.selection_.weights, (1, 0))
    assert ens.selection_.oof_metric == pytest.approx(_logloss(y, formula(raw)), rel=0.05)
    assert ens.selection_.oof_metric == pytest.approx(_logloss(y_test, ens.predict_proba(X_test)), rel=0.2)
    for idx, stats in enumerate(ens.family_stats_):
        assert stats["oof_metric"] == pytest.approx(_logloss(y, _normalize(ens.oof_raw_[:, idx])), rel=1e-9)
    _assert_all_paths_agree(ens, X, tmp_path, device)


@pytest.mark.parametrize("dataset", ["load_digits", "load_wine"])
@pytest.mark.parametrize("selector", ["nn_logistic", "nn_logistic_simplex"])
def test_the_selection_metric_describes_new_rows(selector, dataset):
    datasets = pytest.importorskip("sklearn.datasets")
    X, y = getattr(datasets, dataset)(return_X_y=True)
    test = np.arange(len(y)) % 3 == 0
    ens = _fit(("rf",), X=X[~test], y=y[~test], selector=selector, nfold=5)
    # 1.7 times the metric when the weights of a softmax were used for normalized shares
    assert _logloss(y[test], ens.predict_proba(X[test])) < 1.2 * ens.selection_.oof_metric


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("output", ["softmax", "class_shares"])
def test_both_formulas_for_forests_alone(output, device, monkeypatch, tmp_path):
    X, y = _data()
    _force(monkeypatch, output)
    ens = _fit(("rf", "rf_deep"), device, X, y, num_boost_round=40, early_stopping_rounds=5)
    assert ens.multiclass_output_ == output
    raw, proba = _reference(ens, X)
    offset = np.random.default_rng(1).normal(size=len(y))
    # a common offset of all classes cancels in the softmax, and evens out the shares
    np.testing.assert_allclose(ens.predict(X, offset=offset), FORMULAS[output](raw + offset[:, None]), atol=1e-6)
    booster = ens.to_booster()
    contrib = booster.predict(X[:50], pred_contrib=True).reshape(50, 3, -1).sum(axis=2)
    np.testing.assert_allclose(contrib, raw[:50], atol=1e-6)
    refit = booster.refit(X, y, decay_rate=1.0)
    np.testing.assert_allclose(refit.predict(X), proba, atol=1e-6)
    refit = booster.refit(X, y)
    np.testing.assert_allclose(refit.predict(X), FORMULAS[output](refit.predict(X, raw_score=True)), atol=1e-6)
    _assert_all_paths_agree(ens, X, tmp_path, device)


def _shares(seed, n=1500, models=3, classes=4, sharpness=1.0):
    """Labels, and shares of forests that are the true probabilities to the power of ``sharpness``, with noise."""
    rng = np.random.default_rng(seed)
    p = _softmax(1.5 * rng.normal(size=(n, classes)))
    y = np.array([rng.choice(classes, p=row) for row in p])
    shares = p[:, None, :] ** sharpness * rng.uniform(0.7, 1.3, size=(n, models, classes))
    return shares / shares.sum(axis=2, keepdims=True), y, np.arange(n) % 5


def _loss(X, y, w, b, formula, weight=None):
    p = formula(b + np.tensordot(X, w, (1, 0)))
    return np.average(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, None)), weights=weight)


@pytest.mark.parametrize("simplex", [False, True])
def test_the_better_formula_is_selected(simplex):
    # shares that are probabilities already
    X, y, folds = _shares(0)
    w, b, _, loss, temperature, applied, class_shares = _select_multiclass_weights_or_shares(
        X, y, fold_ids=folds, simplex=simplex, forest_shares=True
    )
    assert class_shares
    assert (temperature, applied) == (1.0, False)
    assert w.sum() == pytest.approx(1)
    assert (b >= 0).all()
    assert loss == pytest.approx(_loss(X, y, w, b, _normalize), rel=0.02)
    softmax = _select_multiclass_weights_or_shares(X, y, fold_ids=folds, simplex=simplex)
    assert not softmax[-1]
    assert loss < softmax[3]
    # shares that are much too close to 1 / K
    X, y, folds = _shares(0, sharpness=0.2)
    result = _select_multiclass_weights_or_shares(X, y, fold_ids=folds, simplex=simplex, forest_shares=True)
    softmax = _select_multiclass_weights_or_shares(X, y, fold_ids=folds, simplex=simplex)
    assert not result[-1]
    np.testing.assert_array_equal(result[0], softmax[0])
    np.testing.assert_array_equal(result[1], softmax[1])
    assert result[2:6] == softmax[2:6]


def test_shares_win_a_near_tie():
    ties = 0
    for sharpness in np.linspace(0.6, 0.9, 16):
        X, y, folds = _shares(1, sharpness=sharpness)
        shares = _select_multiclass_weights_or_shares(
            X, y, fold_ids=folds, forest_shares=True, min_rel_softmax_gain=0.999
        )
        assert shares[-1]
        softmax = _select_multiclass_weights_or_shares(X, y, fold_ids=folds)
        result = _select_multiclass_weights_or_shares(X, y, fold_ids=folds, forest_shares=True)
        assert result[-1] == (softmax[3] >= 0.995 * shares[3])
        assert result[3] == (shares if result[-1] else softmax)[3]
        strict = _select_multiclass_weights_or_shares(
            X, y, fold_ids=folds, forest_shares=True, min_rel_softmax_gain=0.0
        )
        assert strict[-1] == (softmax[3] >= shares[3])
        ties += result[-1] and not strict[-1]
    assert ties > 0
    with pytest.raises(flc.basic.FalcataError, match="min_rel_softmax_gain"):
        _select_multiclass_weights_or_shares(X, y, fold_ids=folds, forest_shares=True, min_rel_softmax_gain=1.0)


def test_shares_are_used_when_nothing_can_be_compared():
    X, y, folds = _shares(0, sharpness=0.2)
    one_fold = (folds == 1).astype(float)
    for fold_ids, weight in ((None, None), (np.zeros_like(folds), None), (None, one_fold), (folds, one_fold)):
        w, b, _, loss, _, _, class_shares = _select_multiclass_weights_or_shares(
            X, y, fold_ids=fold_ids, sample_weight=weight, forest_shares=True
        )
        assert class_shares
        assert loss == pytest.approx(_loss(X, y, w, b, _normalize, weight), rel=1e-9)


def test_forests_that_never_find_the_true_class_leave_it_to_the_intercepts():
    X = np.zeros((300, 20, 3))
    y = np.arange(300) % 3
    X[np.arange(300), :, (y + 1) % 3] = 1.0
    result = _select_multiclass_weights_or_shares(X, y, alphas=(0.0,), forest_shares=True)
    assert result[-1]
    assert result[3] < 1.4  # 5.7 if the weights cannot move and the fit stops


@pytest.mark.parametrize("fit_intercept", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_share_weights_match_a_reference_fit(seed, fit_intercept):
    optimize = pytest.importorskip("scipy.optimize")
    X, y, _ = _shares(seed, n=600, classes=3 + seed)
    X[:, 1] = _shares(seed + 10, n=600, classes=3 + seed)[0][:, 1]  # a forest that knows nothing
    X[::7] *= 0.5  # rows whose shares do not sum to 1
    X[np.arange(0, 600, 50), :, y[::50]] = 0  # rows without any share of their class
    weight = np.random.default_rng(seed).exponential(size=600)
    M, C = X.shape[1:]
    w, b, _, _, _, _, class_shares = _select_multiclass_weights_or_shares(
        X, y, alphas=[0.0], sample_weight=weight, fit_intercept=fit_intercept, forest_shares=True
    )
    assert class_shares

    def objective(theta):
        theta = np.maximum(theta, 0) / max(np.maximum(theta[:M], 0).sum(), 1e-12)
        b = theta[M:] if fit_intercept else np.zeros(C)
        extra_row = (np.log1p(b.sum()) - np.log(np.maximum(b, 1e-12)).mean()) / len(y) if fit_intercept else 0
        return _loss(X, y, theta[:M], b, _normalize, weight) + 0.5e-4 * (b**2).sum() + extra_row

    best = min(
        optimize.minimize(
            objective, start, method="Powell", options={"maxiter": 20000, "xtol": 1e-9, "ftol": 1e-13}
        ).fun
        for start in (np.r_[np.full(M, 1 / M), np.full(C * fit_intercept, 0.01)], np.r_[w, b[: C * fit_intercept]])
    )
    assert objective(np.r_[w, b[: C * fit_intercept]]) <= best + 1e-6
    if not fit_intercept:
        np.testing.assert_array_equal(b, 0)


def test_share_weights_and_sample_weights_and_threads():
    X, y, folds = _shares(3, n=5000)
    weight = (np.arange(5000) % 3).astype(float)
    rows = np.repeat(np.arange(5000), weight.astype(int))
    weighted = _select_multiclass_weights_or_shares(X, y, sample_weight=weight, fold_ids=folds, forest_shares=True)
    repeated = _select_multiclass_weights_or_shares(X[rows], y[rows], fold_ids=folds[rows], forest_shares=True)
    assert weighted[-1]
    assert repeated[-1]
    # not exactly the same: the intercepts are smoothed with one row of average weight
    np.testing.assert_allclose(weighted[0], repeated[0], atol=1e-3)
    np.testing.assert_allclose(weighted[1], repeated[1], atol=1e-3)
    assert weighted[3] == pytest.approx(repeated[3], rel=1e-4)
    scaled = _select_multiclass_weights_or_shares(X, y, sample_weight=weight / 7, fold_ids=folds, forest_shares=True)
    np.testing.assert_allclose(scaled[0], weighted[0], atol=1e-6)
    one = _select_multiclass_weights_or_shares(X, y, fold_ids=folds, forest_shares=True, num_threads=1)
    four = _select_multiclass_weights_or_shares(X, y, fold_ids=folds, forest_shares=True, num_threads=4)
    np.testing.assert_array_equal(one[0], four[0])
    np.testing.assert_array_equal(one[1], four[1])


def test_loss_of_class_shares():
    raw = np.array([[0.2, 0.6, 0.0], [0.0, 0.0, 0.0], [-0.5, 0.3, 0.1], [0.7, 0.0, 0.7]])
    y = np.array([1, 2, 1, 1])
    expected = [0.75, 1 / 3, 0.75, 1e-15]
    loss = eval_oof_loss(raw, y, task="multiclass", metric="class_share_logloss")
    assert loss == pytest.approx(-np.mean(np.log(expected)))
    weight = np.array([1.0, 2.0, 0.5, 0.0])
    loss = eval_oof_loss(raw, y, task="multiclass", metric="class_share_logloss", sample_weight=weight)
    assert loss == pytest.approx(-np.average(np.log(expected), weights=weight))


def test_screening_of_forests_scores_their_shares():
    X, y = _data()
    specs = [ModelSpec(f"rf{i}", {**FAMILIES["rf"], "num_leaves": 3 + 9 * i}) for i in range(4)]
    options = {"include_oblique": False, "feature_interactions": False, "rff_kernel": False, "neural_tabular": False}
    ens = DiverseEnsemble(
        specs=specs, task="multiclass", device_type="cpu", nfold=3, num_boost_round=20, early_stopping_rounds=0,
        successive_halving=True, stage2_top_k=2, stage1_rounds=100, **options,
    ).fit(X, y)  # fmt: skip
    assert ens.successive_halving_applied_
    losses = {row["name"]: row["stage1_loss"] for row in ens.stage1_screened_stats_}
    assert len(losses) == 4
    for spec, stats in zip(ens.specs_, ens.family_stats_, strict=True):
        # the same rounds, but other folds
        assert losses[spec.name] == pytest.approx(stats["oof_metric"], rel=0.1)


def test_saved_models_keep_the_formula_they_were_saved_with():
    X, y = _data()
    params = {"objective": "multiclass", "num_class": 3, "verbosity": -1, "device_type": "cpu", **FAMILIES["rf"]}
    forests = [flc.train({**params, "seed": s}, flc.Dataset(X, y), 10) for s in range(2)]
    # what DiverseEnsemble made of forests before 1.5.0: weights and intercepts of a softmax, but normalized
    old = flc.merge_boosters(forests, weights=[4.0, 2.0], class_intercepts=[0.1, -0.2, 0.1])
    text = old.model_to_string()
    assert "objective=multiclass_class_share num_class:3 class_share\n" in text
    loaded = flc.Booster(model_str=text)
    np.testing.assert_allclose(loaded.predict(X), _normalize(loaded.predict(X, raw_score=True)), rtol=1e-9)
    np.testing.assert_allclose(loaded.predict(X), old.predict(X), rtol=1e-9)


@pytest.mark.parametrize("names", [("rf", "gbdt"), ("rf", "rf")])
def test_forests_that_take_boosting_from_the_base_parameters(names, tmp_path):
    X, y = _data()
    base = FAMILIES["rf"]
    specs = [ModelSpec(f"m{i}", {"boosting": None if name == "rf" else "gbdt"}) for i, name in enumerate(names)]
    options = {"include_oblique": False, "feature_interactions": False, "rff_kernel": False, "neural_tabular": False}
    ens = DiverseEnsemble(
        specs=specs, task="multiclass", base_params=base, nfold=3, num_boost_round=10, device_type="cpu", **options
    ).fit(X, y)
    if names == ("rf", "gbdt"):
        assert ens.multiclass_output_ == "softmax"
    _assert_all_paths_agree(ens, X, tmp_path)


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


def test_share_optimizer_hard_edge_cases():
    """Verify no-intercept one-hot shares, correlated shares, tiny intercepts, overflow, zero-weight NaN, and -inf."""
    # 1. fit_intercept=False with one-hot shares must not stall when a weight approaches 0
    for seed in (5, 7, 11, 17):
        rng = np.random.default_rng(seed)
        n, m, c = 300, 4, 3
        y = rng.integers(0, c, size=n)
        X = np.zeros((n, m, c), dtype=np.float64)
        for j in range(m):
            acc = 0.55 + 0.1 * j
            pred = np.where(rng.random(n) < acc, y, (y + rng.integers(1, c, size=n)) % c)
            X[np.arange(n), j, pred] = 1.0
        w, b, _, loss, _, _, is_shares = _select_multiclass_weights_or_shares(
            X, y, alphas=(0.0,), fit_intercept=False, forest_shares=True
        )
        assert is_shares
        np.testing.assert_array_equal(b, 0.0)
        rand_w = rng.dirichlet(np.ones(m), size=400)
        best_rand = min(_loss(X, y, rw, np.zeros(c), _normalize) for rw in rand_w)
        assert loss <= best_rand * 1.02

    # 2. Correlated shares with CV folds must not stall after 25 line-search halvings
    n = 300
    y = np.arange(n) % 3
    folds = (np.arange(n) % 5).astype(np.uint8)
    X_corr = np.zeros((n, 3, 3), dtype=np.float64)
    patterns = [(0.37, 0.90, 0.39), (0.16, 0.90, 0.17)]
    for i in range(n):
        pat = patterns[i % 2]
        for m, p_true in enumerate(pat):
            for c in range(3):
                X_corr[i, m, c] = p_true if c == y[i] else (1.0 - p_true) / 2.0
    w, _, _, loss, _, _, is_shares = _select_multiclass_weights_or_shares(
        X_corr, y, fold_ids=folds, alphas=(0.0,), simplex=True, calibrate_temperature=False, forest_shares=True
    )
    assert is_shares
    assert loss < 0.15

    # 3. Tiny intercepts must not falsely converge before intercepts grow
    X_tiny = np.zeros((n, 3, 3), dtype=np.float64)
    for i in range(n):
        for m, p_true in enumerate((0.10, 0.19, 0.20)):
            for c in range(3):
                X_tiny[i, m, c] = p_true if c == y[i] else (1.0 - p_true) / 2.0
    _, _, _, loss_tiny, _, _, is_shares_tiny = _select_multiclass_weights_or_shares(
        X_tiny, y, alphas=(0.0,), forest_shares=True
    )
    assert is_shares_tiny
    assert loss_tiny < 1.15

    # 4. Large finite shares rescale by max_pos instead of overflowing to +inf
    raw_big = np.array([[1e308, 1e308, 0.0, -5.0]], dtype=np.float64)
    loss_big = eval_oof_loss(raw_big, np.array([0.0]), task="multiclass", metric="class_share_logloss")
    assert loss_big == pytest.approx(np.log(2.0), rel=1e-12)

    # 5. Stage-1 screening must reject non-finite entries even on zero-weight rows
    oof_nan = np.array([[[1.0, 0.0]], [[np.nan, 0.0]]], dtype=np.float64)
    y_nan = np.array([0.0, 1.0], dtype=np.float64)
    sw_nan = np.array([1.0, 0.0], dtype=np.float64)
    out_s1 = np.empty(1, dtype=np.float64)
    flc.basic._safe_call(
        flc.basic._LIB.FLC_EnsembleScoreStage1OOF(
            oof_nan.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            y_nan.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sw_nan.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(2),
            ctypes.c_int(1),
            ctypes.c_int(2),
            ctypes.c_int(6),
            ctypes.c_double(1.0),
            ctypes.c_int(1),
            out_s1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    assert np.isinf(out_s1[0])
    assert out_s1[0] > 0

    # 6. -inf min_rel_softmax_gain is rejected cleanly
    with pytest.raises(flc.basic.FalcataError, match="min_rel_softmax_gain"):
        _select_multiclass_weights_or_shares(
            X_tiny, y, fold_ids=folds, forest_shares=True, min_rel_softmax_gain=float("-inf")
        )


def test_screening_and_ova_output_label():
    """Screening out a non-forest candidate keeps softmax; multiclassova also predicts softmax."""
    X, y = _data(n=600)
    specs = [
        ModelSpec("rf0", FAMILIES["rf"], archetype=0),
        ModelSpec("rf1", FAMILIES["rf_deep"], archetype=0),
        ModelSpec("gbdt0", {**FAMILIES["gbdt"], "num_leaves": 2, "learning_rate": 0.001}, archetype=0),
    ]
    ens = DiverseEnsemble(
        specs=specs,
        task="multiclass",
        device_type="cpu",
        nfold=3,
        num_boost_round=15,
        early_stopping_rounds=0,
        successive_halving=True,
        stage2_top_k=2,
        stage1_rounds=10,
        include_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        rff_kernel=False,
        neural_tabular=False,
    ).fit(X, y)
    assert ens.multiclass_output_ == "softmax"
    ens.select("nn_logistic_simplex")
    assert ens.multiclass_output_ == "softmax"

    ens_ova = _fit(["gbdt"], X=X, y=y, base_params={"objective": "multiclassova"})
    assert ens_ova.multiclass_output_ == "softmax"
    p_ova = ens_ova.predict_proba(X)
    raw_ova = ens_ova.predict(X, raw_score=True)
    np.testing.assert_allclose(p_ova.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p_ova, _softmax(raw_ova), rtol=1e-12, atol=1e-12)
