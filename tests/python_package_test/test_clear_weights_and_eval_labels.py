# coding: utf-8
"""Removing weights from a constructed Dataset, and the labels of ``eval_y`` in ``FalcataClassifier.fit``."""

import os

import numpy as np
import pytest

import falcata as flc

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(os.getenv("TASK", "") != "cuda", reason="requires TASK=cuda")),
]
OBJECTIVES = {"regression": "l2", "binary": "binary_logloss", "lambdarank": "ndcg"}
N_QUERIES, QUERY_SIZE = 40, 10


def _data(objective):
    rng = np.random.default_rng(0)
    n = N_QUERIES * QUERY_SIZE
    X = rng.normal(size=(n, 4))
    y = X[:, 0] + rng.normal(size=n)
    if objective == "binary":
        y = (y > 0).astype(float)
    elif objective == "lambdarank":
        y = np.clip(np.round(y + 1), 0, 3)
    return X, y, np.repeat(rng.uniform(0.01, 10, N_QUERIES), QUERY_SIZE)


def _params(objective, device):
    params = {"objective": objective, "metric": OBJECTIVES[objective], "eval_at": [3], "num_leaves": 7, "verbose": -1}
    params.update({"num_threads": 2, "device_type": device, "min_data_in_leaf": 5})
    if device == "cuda":
        params["cuda_plan"] = "auto,nonquant_deterministic:on"
    return params


def _dataset(objective, device, weighted=True):
    X, y, w = _data(objective)
    group = [QUERY_SIZE] * N_QUERIES if objective == "lambdarank" else None
    params = _params(objective, device)
    return flc.Dataset(X, y, weight=w if weighted else None, group=group, params=params, free_raw_data=False)


def _clear(dataset, how):
    if how == "none":
        dataset.set_weight(None)
        assert dataset.weight is None
    elif how == "ones":
        dataset.set_weight(np.ones(N_QUERIES * QUERY_SIZE))
    else:
        dataset.set_field("weight", None)
    assert dataset.get_field("weight") is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", list(OBJECTIVES))
@pytest.mark.parametrize("how", ["none", "ones", "field"])
def test_removed_weights_leave_no_trace(how, objective, device):
    X = _data(objective)[0]

    def fit(dataset):
        evals = {}
        bst = flc.train(
            _params(objective, device), dataset, 8, valid_sets=[dataset], callbacks=[flc.record_evaluation(evals)]
        )
        return bst.predict(X, raw_score=True), next(iter(evals["training"].values()))

    want, want_metric = fit(_dataset(objective, device, weighted=False))
    weighted, _ = fit(_dataset(objective, device))
    assert np.abs(want - weighted).max() > 1e-3
    dataset = _dataset(objective, device).construct()
    _clear(dataset, how)
    got, got_metric = fit(dataset)
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(got_metric, want_metric, rtol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", list(OBJECTIVES))
def test_live_booster_trains_on_after_weights_change(objective, device):
    X, _, w = _data(objective)
    params = _params(objective, device)
    reference = flc.Booster(params, _dataset(objective, device, weighted=False).construct())
    dataset = _dataset(objective, device).construct()
    booster = flc.Booster(params, dataset)
    dataset.set_weight(None)
    for _ in range(3):
        reference.update()
        booster.update()
    np.testing.assert_allclose(booster.predict(X, raw_score=True), reference.predict(X, raw_score=True), atol=1e-9)
    assert booster.eval_train()[0][2] == pytest.approx(reference.eval_train()[0][2], rel=1e-9)
    # and back
    dataset.set_weight(w)
    weighted = _dataset(objective, device).construct()
    reference = flc.Booster(params, weighted)
    booster = flc.Booster(params, dataset)
    reference.update()
    booster.update()
    np.testing.assert_allclose(booster.predict(X, raw_score=True), reference.predict(X, raw_score=True), atol=1e-9)
    assert booster.eval_train()[0][2] == pytest.approx(reference.eval_train()[0][2], rel=1e-9)


def _classes(n_classes):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(900, 4))
    code = np.argmax(X[:, :n_classes] + 0.7 * rng.normal(size=(900, n_classes)), axis=1)
    return X, code


def _evals(X, y, **kwargs):
    clf = flc.FalcataClassifier(n_estimators=8, num_leaves=7, n_jobs=2, verbose=-1, device_type="cpu").fit(
        X, y, **kwargs
    )
    return {name: {k: v[-1] for k, v in res.items()} for name, res in clf.evals_result_.items()}


@pytest.mark.parametrize("names", [[1, 2, 3], [5, 3, 9], ["no", "maybe", "yes"], [-1.0, 1.0, 2.0]])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_eval_y_is_encoded_like_y(n_classes, names):
    X, code = _classes(n_classes)
    # encoding sorts the names: give class i the i-th smallest one
    y = np.asarray(sorted(names[:n_classes]))[code]
    want = _evals(X[:600], code[:600], eval_X=X[600:], eval_y=code[600:])
    assert _evals(X[:600], y[:600], eval_X=X[600:], eval_y=y[600:]) == want
    with pytest.warns(flc.basic.FalcataDeprecationWarning):
        assert _evals(X[:600], y[:600], eval_set=[(X[600:], y[600:])]) == want


def test_several_eval_sets_and_the_training_set():
    X, code = _classes(3)
    y = np.asarray(["a", "b", "c"])[code]
    X_tr, y_tr, code_tr = X[:500], y[:500], code[:500]
    want = _evals(X_tr, code_tr, eval_X=(X[500:700], X[700:], X_tr), eval_y=(code[500:700], code[700:], code_tr))
    got = _evals(X_tr, y_tr, eval_X=(X[500:700], X[700:], X_tr), eval_y=(y[500:700], y[700:], y_tr))
    assert len(got) == 3
    assert got == want
    weights = {"a": 1.0, "b": 5.0, "c": 0.5}
    got = _evals(X_tr, y_tr, eval_X=X[500:], eval_y=y[500:], eval_class_weight=[weights])
    want = _evals(
        X_tr, code_tr, eval_X=X[500:], eval_y=code[500:], eval_class_weight=[dict(enumerate(weights.values()))]
    )
    assert got == want
    with pytest.raises(ValueError, match="unseen labels"):
        _evals(X_tr, y_tr, eval_X=X[500:], eval_y=np.full(len(X) - 500, "d"))
    with pytest.raises(ValueError, match="unseen labels"):
        _evals(X_tr, y_tr, eval_X=X[500:], eval_y=np.full(len(X) - 500, "apple"))
    with pytest.raises(ValueError, match="unseen labels"):
        _evals(X_tr, code_tr, eval_X=X[500:], eval_y=code[500:] + 0.5)


def test_eval_labels_in_object_arrays_are_checked_too():
    X, code = _classes(2)
    y = np.asarray(["a", "b"])[code]
    assert _evals(X, y, eval_X=X, eval_y=y.astype(object)) == _evals(X, y, eval_X=X, eval_y=y.copy())
    with pytest.raises(ValueError, match="unseen labels"):
        _evals(X, y, eval_X=X, eval_y=np.where(code == 1, "b", "apple").astype(object))
    with pytest.raises(ValueError, match="unseen labels"):
        _evals(X, code, eval_X=X, eval_y=(code + 0.5).astype(object))
    with pytest.raises(ValueError, match="unseen labels"):
        _evals(X, np.asarray(["1", "2"])[code], eval_X=X, eval_y=np.asarray([11, 22])[code])
    with pytest.raises(ValueError, match="unseen labels"):
        _evals(X, code == 1, eval_X=X, eval_y=np.asarray(["False", "True"])[code])


def test_weights_of_a_wrong_length_do_not_clear():
    dataset = _dataset("regression", "cpu").construct()
    before = dataset.get_field("weight")
    with pytest.raises(flc.basic.FalcataError, match="Length of weights"):
        dataset.set_weight(np.ones(10))
    with pytest.raises(ValueError, match="empty"):
        dataset.set_weight(np.ones(0))
    with pytest.raises(TypeError, match="weight"):
        dataset.set_weight(np.ones((dataset.num_data(), 2)))
    np.testing.assert_array_equal(dataset.get_field("weight"), before)
    subset = _dataset("regression", "cpu").subset(np.arange(50)).set_weight(np.ones(3))
    with pytest.raises(flc.basic.FalcataError, match="Length of weights"):
        subset.construct()


def test_eval_y_that_is_y_keeps_its_own_weights():
    X, code = _classes(2)
    y = np.asarray(["a", "b"])[code]
    kwargs = {"eval_X": X, "eval_sample_weight": [np.where(code == 1, 10.0, 1.0)]}
    assert _evals(X, y, eval_y=y, **kwargs) == _evals(X, y, eval_y=y.copy(), **kwargs)


@pytest.mark.parametrize("weight", [None, 1.0])
def test_removed_weights_stay_removed_when_the_dataset_is_rebuilt(weight):
    X, y, w = _data("regression")
    parent = flc.Dataset(X, y, weight=w, free_raw_data=False, params={"device_type": "cpu"})
    subset = parent.subset(np.arange(300)).construct()
    assert subset.get_field("weight") is not None
    subset.set_weight(weight if weight is None else np.full(300, weight))
    params = {**_params("regression", "cpu"), "max_bin": 31}
    bst = flc.train(params, subset, 5)
    want = flc.train(params, flc.Dataset(X, y, free_raw_data=False).subset(np.arange(300)), 5)
    np.testing.assert_allclose(bst.predict(X), want.predict(X), rtol=1e-9)


def test_removing_absent_weights_does_not_change_the_dataset():
    X, y, _ = _data("regression")
    dataset = flc.Dataset(X, y, params={"device_type": "cpu"}).construct()
    version = dataset.version
    dataset.set_weight(None).set_weight(np.ones(len(y)))
    assert dataset.version == version
    params = {"objective": "ordinal_cdf", "tree_mode": "vector_leaf", "verbose": -1}
    params.update({"device_type": "cpu", "num_threads": 2})
    dataset = flc.Dataset(X, np.clip(np.round(y + 1), 0, 3), params=params).construct()
    booster = flc.Booster(params, dataset)
    dataset.set_weight(None)
    booster.update()
    assert booster.num_trees() > 0
