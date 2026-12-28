# coding: utf-8
"""``offset`` and ``exposure`` at prediction are added exactly once, whatever makes the prediction."""

import os

import numpy as np
import pytest

import falcata as flc
from falcata import DiverseEnsemble, ModelSpec

pd = pytest.importorskip("pandas")

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(os.getenv("TASK", "") != "cuda", reason="requires TASK=cuda")),
]
TREE = {"num_leaves": 15, "learning_rate": 0.1, "min_data_in_leaf": 10}
GBDT = ModelSpec("gbdt", TREE)
LINEAR = ModelSpec("linear", {**TREE, "num_leaves": 7, "linear_tree": True})
LOG1P = ModelSpec("log1p", TREE, target_transform="log1p")
NAMES = list("abcde")


def _data(task="regression", n=900):
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.normal(size=(n, 5)).astype(np.float32), columns=NAMES)
    z = X["a"] + np.sin(3 * X["b"]) + 0.3 * rng.normal(size=n)
    if task == "binary":
        return X, (z > 0).to_numpy().astype(int)
    if task == "multiclass":
        return X, np.digitize(z, [-0.7, 0.7])
    return X, np.exp(0.8 * z).to_numpy()


def _fit(specs, task="regression", device="cpu", **kwargs):
    X, y = _data(task)
    args = {"nfold": 3, "num_boost_round": 20, "early_stopping_rounds": 0, "include_oblique": False, "seed": 1}
    args.update({"feature_interactions": False, "groupby_aggs": False, "missing_summary": False, "row_stats": False})
    args.update(kwargs)
    ens = DiverseEnsemble(specs=specs, task=task, base_params={"num_threads": 2}, device_type=device, **args)
    return ens.fit(X, y), X


def _offsets(n):
    return [1.0, np.linspace(-1.0, 1.0, n)]


def _logit(p):
    return np.log(p) - np.log1p(-p)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("others", [[LINEAR], [LOG1P], [LINEAR, LOG1P], []], ids=["linear", "log1p", "both", "trees"])
def test_regression_offset_is_added_once(others, device):
    ens, X = _fit([GBDT, *others], device=device)
    ens.select("mean")
    for data in (X, X[NAMES[::-1]] if others else X, X.to_numpy()):
        for raw_score in (False, True):
            pred = ens.predict(data, raw_score=raw_score)
            for offset in _offsets(len(X)):
                got = ens.predict(data, raw_score=raw_score, offset=offset)
                np.testing.assert_allclose(got, pred + offset, rtol=1e-9, atol=1e-9)
                got = ens.predict(data, raw_score=raw_score, exposure=np.exp(offset))
                np.testing.assert_allclose(got, pred + offset, rtol=1e-9, atol=1e-9)


def test_compressed_and_stacked_ensembles_add_the_offset_once():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(900, 6)).astype(np.float32)
    y = X[:, 0] + X[:, 1] ** 2 + rng.normal(size=900)
    specs = [ModelSpec(f"depth{d}", {"max_depth": d, "num_leaves": 2**d}) for d in (2, 4)]
    args = {"num_boost_round": 30, "early_stopping_rounds": 0, "include_oblique": False, "selector": "nn_ridge"}
    args.update({"meta_learner": "gbdt_residual", "l2_eval_mode": "nested", "seed": 11, "device_type": "cpu"})
    ens = DiverseEnsemble(specs=specs, task="regression", nfold=3, base_params={"num_threads": 2}, **args)
    ens.fit(X, y, fold_ids=np.arange(900, dtype=np.int32) % 3)
    assert ens.l2_applied_
    pred = ens.predict(X)
    np.testing.assert_allclose(ens.predict(X, offset=2.0), pred + 2.0, rtol=1e-9)
    ens, X = _fit([GBDT, LINEAR], meta_learner="linear")
    ens.compress("auto")
    pred = ens.predict(X)
    np.testing.assert_allclose(ens.predict(X, offset=2.0), pred + 2.0, rtol=1e-9)


@pytest.mark.parametrize("objective", ["regression", "poisson", "binary"])
def test_a_compressed_ensemble_adds_the_offset(objective):
    params = {"objective": "poisson"} if objective == "poisson" else {}
    ens, X = _fit([ModelSpec("gbdt", {**TREE, **params})], "binary" if objective == "binary" else "regression")
    ens.select("mean")
    ens.compress("auto")
    pred, offset = ens.predict(X), np.linspace(-1.0, 1.0, len(X))
    want = {"regression": pred + offset, "poisson": pred * np.exp(offset)}
    want["binary"] = 1.0 / (1.0 + np.exp(-(_logit(pred) + offset))) if objective == "binary" else None
    np.testing.assert_allclose(ens.predict(X, offset=offset), want[objective], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("params", [{"objective": "poisson"}, {"reg_sqrt": True}], ids=["poisson", "reg_sqrt"])
def test_members_with_one_link_use_its_scale(params):
    specs = [ModelSpec("m1", {**TREE, **params}), ModelSpec("m2", {**TREE, "num_leaves": 5, **params})]
    ens, X = _fit(specs)
    ens.select("mean")
    assert len(ens.link_target_boosters_) == 2
    pred = ens.predict(X)
    for offset in _offsets(len(X)):
        want = pred * np.exp(offset)
        if "reg_sqrt" in params:
            root = np.sign(pred) * np.sqrt(np.abs(pred)) + offset
            want = np.sign(root) * root**2
        np.testing.assert_allclose(ens.predict(X, offset=offset), want, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ens.predict(X, offset=0.0), pred, rtol=1e-12)
    with pytest.raises(ValueError, match="num_iteration"):
        ens.predict(X, offset=0.0, num_iteration=1)
    ens.select("best")  # one Booster
    pred = ens.predict(X, raw_score=True) + 0.5
    want = np.exp(pred) if "reg_sqrt" not in params else np.sign(pred) * pred**2
    np.testing.assert_allclose(ens.predict(X, offset=0.5), want, rtol=1e-9)
    np.testing.assert_allclose(ens.predict(X, offset=0.5, raw_score=True), pred, rtol=1e-9)


def test_members_with_different_links_refuse_an_offset():
    ens, X = _fit([GBDT, ModelSpec("poisson", {**TREE, "objective": "poisson"})])
    ens.select("mean")
    with pytest.raises(ValueError, match="different link"):
        ens.predict(X, offset=1.0)


@pytest.mark.parametrize("specs", [[GBDT], [GBDT, LINEAR]], ids=["trees", "hybrid"])
def test_binary_offset_moves_the_margin(specs):
    ens, X = _fit(specs, "binary")
    ens.select("mean")
    raw = ens.predict(X, raw_score=True)
    np.testing.assert_allclose(_logit(ens.predict(X)), raw, rtol=1e-7, atol=1e-7)
    for offset in _offsets(len(X)):
        np.testing.assert_allclose(ens.predict(X, offset=offset, raw_score=True), raw + offset, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(_logit(ens.predict(X, offset=offset)), raw + offset, rtol=1e-7, atol=1e-7)


def test_multiclass_offset_is_added_to_every_class():
    ens, X = _fit([GBDT, LINEAR], "multiclass")
    raw = ens.predict(X, raw_score=True)
    offset = np.linspace(-1.0, 1.0, len(X))
    np.testing.assert_allclose(ens.predict(X, offset=offset, raw_score=True), raw + offset[:, None], atol=1e-9)
    np.testing.assert_allclose(ens.predict(X, offset=offset), ens.predict(X), atol=1e-9)  # softmax does not move


@pytest.mark.parametrize("intercept", [0.3, -0.3])
def test_an_exposure_scales_the_intercept_of_a_poisson_blend(intercept):
    ens, X = _fit([ModelSpec(f"m{n}", {**TREE, "num_leaves": n, "objective": "poisson"}) for n in (5, 15)])
    ens.select("mean")
    ens._link_target_only_intercept = intercept
    np.testing.assert_allclose(ens.predict(X, exposure=3.0), 3.0 * ens.predict(X), rtol=1e-9)


def test_limits_of_linear_poisson_members_apply_before_the_offset():
    poisson = {**TREE, "num_leaves": 5, "objective": "poisson"}
    ens, X = _fit([ModelSpec("m1", {**poisson, "linear_tree": True}), ModelSpec("m2", poisson)])
    ens.select("mean")
    assert any(clip is not None for _, _, clip in ens.link_target_boosters_)
    for scale in (1.0, 50.0):  # some rows of 50 * X are beyond the limits
        data = scale * X
        pred = ens.predict(data)
        np.testing.assert_allclose(ens.predict(data, exposure=1000.0), 1000.0 * pred, rtol=1e-7)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_random_forest_adds_the_offset_to_the_average_of_its_trees(task, device):
    X, y = _data(task)
    params = {"objective": task, "boosting": "rf", "bagging_freq": 1, "bagging_fraction": 0.6, "num_leaves": 7}
    params.update({"verbose": -1, "num_threads": 2, "device_type": device})
    params.update({"num_class": 3} if task == "multiclass" else {})
    bst = flc.train(params, flc.Dataset(X, y), 10)
    for num_iteration in (None, 4):
        pred = bst.predict(X, num_iteration=num_iteration, device=device)
        got = bst.predict(X, num_iteration=num_iteration, offset=0.0, device=device)
        np.testing.assert_allclose(got, pred, rtol=1e-12)
        got = bst.predict(X, num_iteration=num_iteration, offset=0.7, device=device)
        if task == "regression":
            np.testing.assert_allclose(got, pred + 0.7, rtol=1e-9)
        elif task == "binary":
            np.testing.assert_allclose(_logit(got), _logit(pred) + 0.7, rtol=1e-9, atol=1e-9)
        else:
            # class shares are normalized, not put through a softmax, so a common offset does not cancel
            raw = bst.predict(X, num_iteration=num_iteration, raw_score=True, device=device)
            shares = np.maximum(raw / (num_iteration or 10) + 0.7, 0.0)
            np.testing.assert_allclose(got, shares / shares.sum(axis=1, keepdims=True), rtol=1e-9)
            assert np.abs(got - pred).max() > 0.1


@pytest.mark.parametrize("task", ["binary", "multiclass"])
def test_random_fourier_feature_members_keep_the_probabilities(task):
    ens, X = _fit([GBDT, ModelSpec("small", {**TREE, "num_leaves": 4})], task, rff_kernel=True)
    if task == "binary":
        ens.select("mean")
    assert ens.rff_weight_ != 0.0
    for data in (X, X[NAMES[::-1]]):
        pred = ens.predict(data)
        np.testing.assert_allclose(ens.predict(data, offset=0.0), pred, rtol=1e-9)
        if task == "binary":
            got = _logit(ens.predict(data, offset=0.5))
            np.testing.assert_allclose(got, _logit(pred) + 0.5, rtol=1e-7, atol=1e-7)


def test_ensembles_pickled_without_a_unified_booster():
    ens, X = _fit([GBDT], "binary")
    pred = ens.predict(X)
    state = ens.__getstate__()
    for name in ("unified_booster_", "l2_applied_", "linear_booster_"):
        del state[name]
    ens = DiverseEnsemble.__new__(DiverseEnsemble)
    ens.__setstate__(state)
    np.testing.assert_allclose(ens.predict(X, offset=0.0), pred, rtol=1e-9)
    ens, X = _fit([ModelSpec("poisson", {**TREE, "objective": "poisson"})])
    del ens.unified_booster_
    np.testing.assert_allclose(ens.predict(X, exposure=2.0), 2.0 * ens.predict(X), rtol=1e-9)


def test_members_with_a_softplus_link():
    specs = [ModelSpec(f"m{n}", {**TREE, "num_leaves": n, "objective": "cross_entropy_lambda"}) for n in (5, 15)]
    X, _ = _data()
    y = np.random.default_rng(1).uniform(size=len(X))
    args = {"nfold": 3, "num_boost_round": 10, "early_stopping_rounds": 0, "include_oblique": False}
    ens = DiverseEnsemble(specs=specs, task="regression", base_params={"num_threads": 2}, device_type="cpu", **args)
    ens.fit(X, y).select("mean")
    pred = ens.predict(X)
    np.testing.assert_allclose(ens.predict(X, offset=0.0), pred, rtol=1e-12)
    margin = np.log(np.expm1(pred)) + 0.7
    np.testing.assert_allclose(ens.predict(X, offset=0.7), np.log1p(np.exp(margin)), rtol=1e-9)


def test_blended_probabilities_outside_their_range():
    X, y = _data("regression")
    specs = [ModelSpec(f"m{n}", {**TREE, "num_leaves": n, "objective": "cross_entropy"}) for n in (5, 15)]
    args = {"include_oblique": False, "feature_interactions": False, "groupby_aggs": False}
    ens = DiverseEnsemble(specs=specs, task="regression", nfold=3, num_boost_round=20, seed=1, **args)
    ens.fit(X, y / (1.0 + y)).select("mean")
    member = ens.family_boosters_[0][0]
    blend = np.array([-0.1, 0.0, 0.2, 1.0, 1.1])
    same = member._apply_offset(blend, 0.0, False, False, from_prediction=True)
    np.testing.assert_array_equal(same, blend)
    moved = member._apply_offset(blend, 0.5, False, False, from_prediction=True)
    want = 1.0 / (1.0 + np.exp(-(_logit(0.2) + 0.5)))
    np.testing.assert_allclose(moved, [0.0, 0.0, want, 1.0, 1.0], rtol=1e-12)
    pred = ens.predict(X)
    want = 1.0 / (1.0 + np.exp(-(_logit(pred) + 0.5)))
    np.testing.assert_allclose(ens.predict(X, offset=0.5), want, rtol=1e-9)


@pytest.mark.parametrize("objective", ["regression", "poisson", "multiclass"])
def test_temperature_does_not_scale_the_offset(objective):
    X, y = _data("multiclass" if objective == "multiclass" else "regression")
    params = {**TREE, "objective": objective, "verbose": -1, "num_threads": 2}
    params.update({"num_class": 3} if objective == "multiclass" else {})
    parts = [flc.train({**params, "linear_tree": linear}, flc.Dataset(X, y), 5) for linear in (False, True)]
    head = {
        "objective": "multiclass num_class:3" if objective == "multiclass" else objective,
        "num_classes": 3 if objective == "multiclass" else 1,
    }
    bst = flc.Booster.create_composite_hybrid(
        primary=parts[0], linear=parts[1], linear_weight=0.5, temperature=2.0, **head
    )
    want = {"regression": bst.predict(X) + np.log(4.0), "poisson": 4.0 * bst.predict(X), "multiclass": bst.predict(X)}
    np.testing.assert_allclose(bst.predict(X, exposure=4.0), want[objective], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(bst.predict(X, offset=np.zeros(len(X))), bst.predict(X), rtol=1e-12)
    if objective in ("regression", "poisson"):
        pred = bst.predict(X)
        np.testing.assert_allclose(
            bst._apply_offset(pred, 4.0, True, False, from_prediction=True), want[objective], rtol=1e-12, atol=1e-12
        )
    if objective == "regression":
        assert np.all(np.isfinite(bst.predict(X, offset=1e308)))


def test_large_offsets_and_empty_batches():
    ens, X = _fit([ModelSpec(f"m{n}", {**TREE, "num_leaves": n, "objective": "poisson"}) for n in (5, 15)])
    ens.select("mean")
    ens_max = np.log(np.finfo(np.float64).max) - np.log(ens.predict(X).max())
    assert np.all(np.isfinite(ens.predict(X, offset=ens_max - 1.0)))
    # an offset common to all classes cancels in a softmax, however large it is
    X_mc, y_mc = _data("multiclass")
    clf = flc.FalcataClassifier(n_estimators=5, verbose=-1, n_jobs=2).fit(X_mc, y_mc)
    np.testing.assert_allclose(clf.predict_proba(X_mc, offset=1e17), clf.predict_proba(X_mc), rtol=1e-12)
    bst = ens.family_boosters_[0][0]
    assert bst.predict(X.to_numpy()[:0], offset=1.0).shape == (0,)
    with pytest.raises(ValueError, match="strictly positive"):
        bst.predict(X.to_numpy()[:0], exposure=-1.0)


def test_invalid_offsets_are_refused():
    ens, X = _fit([GBDT, LINEAR])
    for model in (ens, ens.family_boosters_[0][0]):
        with pytest.raises(ValueError, match="number of rows"):
            model.predict(X, offset=np.zeros(7))
        with pytest.raises(ValueError, match="at most one"):
            model.predict(X, offset=1.0, exposure=1.0)
        with pytest.raises(ValueError, match="finite"):
            model.predict(X, offset=np.nan)
        with pytest.raises(ValueError, match="cannot be combined"):
            model.predict(X, offset=1.0, pred_leaf=True)


def test_classifier_uses_offset_and_exposure():
    X, y = _data("binary")
    clf = flc.FalcataClassifier(n_estimators=10, num_leaves=7, n_jobs=2, verbose=-1).fit(X, y)
    raw = clf.predict(X, raw_score=True)
    assert 0 < clf.predict(X).mean() < 1
    assert clf.predict(X, offset=20.0).min() == 1
    assert clf.predict(X, exposure=np.exp(-20.0)).max() == 0
    offset = np.where(np.arange(len(X)) % 2 == 0, 20.0, -20.0)
    np.testing.assert_array_equal(clf.predict(X, offset=offset), offset > 0)
    np.testing.assert_allclose(clf.predict(X, offset=offset, raw_score=True), raw + offset, rtol=1e-12)
    proba = clf.predict_proba(X, offset=0.5)
    np.testing.assert_allclose(proba[:, 1], clf.booster_.predict(X, offset=0.5), rtol=1e-12)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-12)


@pytest.mark.parametrize("objective", ["multiclass", "multiclassova"])
def test_multiclass_classifier_uses_offset(objective):
    X, y = _data("multiclass")
    clf = flc.FalcataClassifier(objective=objective, n_estimators=10, num_leaves=7, n_jobs=2, verbose=-1).fit(X, y)
    raw = clf.predict(X, raw_score=True)
    np.testing.assert_allclose(clf.predict(X, raw_score=True, offset=2.0), raw + 2.0, rtol=1e-12)
    np.testing.assert_allclose(clf.predict_proba(X, offset=2.0), clf.booster_.predict(X, offset=2.0), rtol=1e-12)


@pytest.mark.skipif(os.getenv("TASK", "") != "cuda", reason="requires TASK=cuda")
@pytest.mark.parametrize("library", ["cupy", "torch"])
@pytest.mark.parametrize("objective", ["regression", "poisson", "multiclass"])
def test_device_arrays_keep_their_library(objective, library):
    lib = pytest.importorskip(library)
    X, y = _data("multiclass" if objective == "multiclass" else "regression")
    X = X.to_numpy()
    params = {"objective": objective, "verbose": -1, "num_threads": 2}
    params.update({"num_class": 3} if objective == "multiclass" else {})
    bst = flc.train(params, flc.Dataset(X, y), 10)

    def put(values):
        return lib.asarray(values) if library == "cupy" else lib.from_numpy(values).cuda()

    def get(values):
        return values.get() if library == "cupy" else values.cpu().numpy()

    offset = np.linspace(-1.0, 1.0, len(X))
    for raw_score in (False, True):
        want = bst.predict(X, offset=offset, raw_score=raw_score, device="cpu")
        for given in ({"offset": offset}, {"offset": put(offset)}, {"exposure": put(np.exp(offset))}):
            got = bst.predict(put(X), raw_score=raw_score, **given)
            assert isinstance(got, lib.ndarray if library == "cupy" else lib.Tensor)
            np.testing.assert_allclose(get(got), want, rtol=1e-12, atol=1e-12)
            host = bst.predict(X, raw_score=raw_score, device="cpu", **given)
            assert isinstance(host, np.ndarray)
            np.testing.assert_allclose(host, want, rtol=1e-12, atol=1e-12)
        exact = bst.predict(X, raw_score=raw_score, device="cpu", exposure=np.exp(offset))
        got = bst.predict(put(X), raw_score=raw_score, exposure=put(np.exp(offset)), deterministic=True)
        np.testing.assert_array_equal(get(got), exact)
        one = bst.predict(put(X), raw_score=raw_score, exposure=2.0)
        np.testing.assert_allclose(get(one), bst.predict(X, raw_score=raw_score, exposure=2.0), rtol=1e-12)
        one = bst.predict(put(X), raw_score=raw_score, exposure=2.0, deterministic=True)
        np.testing.assert_array_equal(get(one), bst.predict(X, raw_score=raw_score, exposure=2.0, device="cpu"))
        reverse = bst.predict(put(X), raw_score=raw_score, offset=offset[::-1])
        want = bst.predict(X, raw_score=raw_score, offset=offset[::-1], device="cpu")
        np.testing.assert_allclose(get(reverse), want, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(os.getenv("TASK", "") != "cuda", reason="requires TASK=cuda")
@pytest.mark.parametrize("library", ["cupy", "torch"])
@pytest.mark.parametrize("task", ["binary", "multiclass", "signed"])
def test_blends_without_a_whole_booster_take_device_arrays(task, library):
    lib = pytest.importorskip(library)
    if task in ("binary", "multiclass"):
        ens, X = _fit([GBDT, LINEAR], task, device="cuda")
        ens.select("nn_logistic" if task == "multiclass" else "mean")
    else:
        ens, X = _fit([ModelSpec("signed", TREE, signed_magnitude=True), LINEAR], device="cuda")
        ens.select("best")
    X = X.to_numpy()
    data = lib.asarray(X) if library == "cupy" else lib.from_numpy(X).cuda()
    offset = np.linspace(-1.0, 1.0, len(X))
    got = ens.predict(data, offset=offset)
    got = got if isinstance(got, np.ndarray) else (got.get() if library == "cupy" else got.cpu().numpy())
    np.testing.assert_allclose(got, ens.predict(X, offset=offset), rtol=1e-9, atol=1e-9)
    if task == "binary":
        got_det = ens.predict(data, offset=offset, deterministic=True)
        got_det = (
            got_det
            if isinstance(got_det, np.ndarray)
            else (got_det.get() if library == "cupy" else got_det.cpu().numpy())
        )
        np.testing.assert_array_equal(got_det, ens.predict(X, offset=offset, deterministic=True))


def test_compressed_classifier_preserves_margins_with_offset():
    X, y = _data("binary")
    clf = flc.FalcataClassifier(n_estimators=12, max_depth=3, num_leaves=7, n_jobs=2, verbose=-1).fit(X, y)
    clf.compress("add", mode="sign")
    base_proba = clf.predict_proba(X)
    base_raw = clf.predict(X, raw_score=True)
    np.testing.assert_allclose(clf.predict_proba(X, offset=0.0), base_proba, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(clf.predict(X, raw_score=True, offset=0.5), base_raw + 0.5, rtol=1e-12, atol=1e-12)
    shifted = 1.0 / (1.0 + np.exp(-(base_raw + 0.5)))
    np.testing.assert_allclose(clf.predict_proba(X, offset=0.5)[:, 1], shifted, rtol=1e-12, atol=1e-12)


def test_random_forest_start_iteration_slice_and_open_range():
    X, y = _data("regression")
    bst = flc.train(
        {"boosting_type": "rf", "bagging_fraction": 0.7, "bagging_freq": 1, "verbose": -1, "num_threads": 2},
        flc.Dataset(X, y),
        8,
    )
    for start, num in [(2, 4), (3, 10), (5, None)]:
        base = bst.predict(X, start_iteration=start, num_iteration=num)
        np.testing.assert_allclose(
            bst.predict(X, start_iteration=start, num_iteration=num, offset=1.25), base + 1.25, rtol=1e-12
        )


@pytest.mark.skipif(os.getenv("TASK", "") != "cuda", reason="requires TASK=cuda")
def test_cuda_invalid_offset_leaves_inplace_scores_intact():
    cupy = pytest.importorskip("cupy")
    X, y = _data("regression")
    bst = flc.train({"objective": "regression", "verbose": -1, "num_threads": 2}, flc.Dataset(X, y), 6)
    scores = cupy.asarray(bst.predict(X, raw_score=True), dtype=cupy.float64)
    snapshot = scores.copy()
    bad_offset = cupy.zeros(len(X), dtype=cupy.float64)
    bad_offset[-1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        bst._apply_offset(scores, bad_offset, False, False)
    np.testing.assert_array_equal(cupy.asnumpy(scores), cupy.asnumpy(snapshot))


@pytest.mark.skipif(os.getenv("TASK", "") != "cuda", reason="requires TASK=cuda")
@pytest.mark.parametrize(
    "specs", [[GBDT], [GBDT, LINEAR], [GBDT, LOG1P], "sqrt"], ids=["trees", "linear", "log1p", "sqrt"]
)
def test_ensemble_takes_device_arrays_with_an_offset(specs):
    cupy = pytest.importorskip("cupy")
    if specs == "sqrt":
        specs = [ModelSpec(f"m{n}", {**TREE, "num_leaves": n, "reg_sqrt": True}) for n in (5, 15)]
    ens, X = _fit(specs, device="cuda")
    ens.select("mean")
    X = X.to_numpy()
    offset = np.linspace(-1.0, 1.0, len(X))
    want = ens.predict(X, offset=offset)
    plain = ens.predict(cupy.asarray(X))
    for data in (X, cupy.asarray(X)):
        for given in (offset, cupy.asarray(offset)):
            got = ens.predict(data, offset=given)
            assert type(got) is (np.ndarray if data is X else type(plain))
            np.testing.assert_allclose(cupy.asnumpy(got), want, rtol=1e-9, atol=1e-9)
