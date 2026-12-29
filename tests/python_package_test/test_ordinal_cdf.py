# coding: utf-8
"""Tests for objective="ordinal_cdf": thresholds, gradients, output transform, expected value and refusals."""

import ctypes
import os
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse

import falcata as flc

_HAS_CUDA = os.environ.get("TASK", "") == "cuda"
_DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not _HAS_CUDA, reason="requires TASK=cuda"))]
_REQUIRES_CUDA = pytest.mark.skipif(not _HAS_CUDA, reason="requires TASK=cuda")


def _make_data(n=1500, d=6, seed=0, tick=0.5):
    """Zero-inflated, heavy-tailed target, censored at +-3; tick=None leaves it continuous."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    raw = 0.8 * X[:, 0] - 0.6 * X[:, 1] + rng.standard_t(df=2.2, size=n)
    if tick is not None:
        raw = np.round(raw / tick) * tick
    active = rng.random(n) < 0.4
    return X, np.where(active, np.clip(raw, -3.0, 3.0), 0.0).astype(np.float32)


def _params(device="cpu", **kwargs):
    return {
        "objective": "ordinal_cdf",
        "device_type": device,
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "verbose": -1,
        "num_threads": 4,
        "seed": 3,
        **kwargs,
    }


def _train(X, y, rounds=10, weight=None, **kwargs):
    params = _params(**kwargs)
    return flc.train(params, flc.Dataset(X, y, weight=weight, params={"device_type": params["device_type"]}), rounds)


def _tails(y, thresholds):
    return np.column_stack([(y >= t) if t > 0 else (y <= t) for t in thresholds]).astype(np.float64)


def _reference_transform(raw, thresholds):
    p = 1.0 / (1.0 + np.exp(-raw))
    lower = int(np.sum(np.asarray(thresholds) <= 0))
    if 0 < lower < len(thresholds):
        inner = p[:, lower - 1 : lower + 1]
        inner /= np.maximum(inner.sum(axis=1, keepdims=True), 1.0)
    p[:, :lower] = np.minimum.accumulate(p[:, :lower][:, ::-1], axis=1)[:, ::-1]
    p[:, lower:] = np.minimum.accumulate(p[:, lower:], axis=1)
    return p


def _reference_mean(p, thresholds, y, w):
    """Brute force: probability of every label bin times the bin's weighted mean training label."""
    thresholds = np.asarray(thresholds, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    lower = int(np.sum(thresholds <= 0))
    num_bins = len(thresholds) + 1
    tails = _tails(y, thresholds)
    # a row's bin: how far its indicators reach from zero
    bins = lower - tails[:, :lower].sum(axis=1).astype(int) + tails[:, lower:].sum(axis=1).astype(int)
    out = np.zeros(len(p))
    for b in range(num_bins):
        rows = bins == b
        if w[rows].sum() > 0:
            mean = np.average(y[rows], weights=w[rows])
        elif b == 0:
            mean = thresholds[0]
        elif b == num_bins - 1:
            mean = thresholds[-1]
        else:
            mean = 0.5 * (thresholds[b - 1] + thresholds[b])
        if b < lower:
            prob = p[:, b] - (p[:, b - 1] if b > 0 else 0.0)
        elif b > lower:
            prob = p[:, b - 1] - (p[:, b] if b < num_bins - 1 else 0.0)
        else:
            prob = 1.0 - (p[:, lower - 1] if lower > 0 else 0.0) - (p[:, lower] if lower < num_bins - 1 else 0.0)
        out += prob * mean
    return out


@pytest.mark.parametrize("device", _DEVICES)
def test_scalar_mode_equals_separate_binary_boosters(device):
    X, y = _make_data()
    thresholds = [-1.75, -0.25, 0.25, 0.75, 2.25]
    y[X[:, 0] > 2.4] = 3.0  # a rare, separable tail: needs the step limit of objective=binary
    common = {"boost_from_average": True, "min_sum_hessian_in_leaf": 1e-3}
    if device == "cuda":  # floating-point atomics could flip a near tie in one of the trainings
        common["cuda_plan"] = "auto,nonquant_deterministic:on"
    raw = _train(X, y, device=device, ordinal_thresholds=thresholds, **common).predict(X, raw_score=True)
    for k, target in enumerate(_tails(y, thresholds).T):
        params = {**_params(device, **common), "objective": "binary"}
        binary = flc.train(params, flc.Dataset(X, target, params={"device_type": device}), 10)
        np.testing.assert_allclose(raw[:, k], binary.predict(X, raw_score=True), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
@pytest.mark.parametrize("weighted", [False, True])
def test_transform_and_mean_match_brute_force(device, tree_mode, weighted):
    X, y = _make_data(seed=1)
    # uneven spacing, an empty bin (2.6 to 2.9) and labels far beyond the last thresholds
    y[:5] = [40.0, -25.0, 9.0, -7.0, 12.0]
    thresholds = np.float32([-2.75, -0.25, 0.0, 0.25, 1.75, 2.6, 2.9]).astype(np.float64).tolist()
    w = np.random.default_rng(2).uniform(0.1, 3.0, len(y)).astype(np.float32) if weighted else None
    bst = _train(X, y, weight=w, device=device, tree_mode=tree_mode, ordinal_thresholds=thresholds)
    raw = bst.predict(X, raw_score=True)
    p = bst.predict(X)
    assert p.shape == (len(y), len(thresholds))
    np.testing.assert_allclose(p, _reference_transform(raw, thresholds), rtol=1e-12)
    assert np.all(np.diff(p[:, :3], axis=1) >= 0)
    assert np.all(np.diff(p[:, 3:], axis=1) <= 0)
    assert np.all(p[:, 2] + p[:, 3] <= 1.0 + 1e-15)
    weights = np.ones(len(y)) if w is None else w.astype(np.float64)
    mean = bst.predict_ordinal_mean(X)
    np.testing.assert_allclose(mean, _reference_mean(p, thresholds, y, weights), rtol=1e-10, atol=1e-10)
    info = bst.ordinal_info()
    np.testing.assert_array_equal(info["thresholds"], thresholds)
    np.testing.assert_allclose(mean, info["center"] + p @ info["coefficients"], rtol=1e-12, atol=1e-13)


def test_mean_of_perfect_indicators_is_the_label():
    X, y = _make_data(seed=4)
    bst = _train(X, y, rounds=1)
    info = bst.ordinal_info()
    # ticks: one threshold per gap, so each width is the tick step and the sum rebuilds the label
    np.testing.assert_allclose(np.abs(info["coefficients"]), 0.5, rtol=1e-12)
    np.testing.assert_allclose(bst._ordinal_expected_value(_tails(y, info["thresholds"])), y, atol=1e-12)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("boost_from_average", [False, True])
def test_a_threshold_without_rows_on_one_side_gets_no_trees(device, quantized, boost_from_average):
    X, y = _make_data(n=1200, seed=17)
    y = np.clip(y, -2.0, 2.0)
    params = _params(
        device,
        ordinal_thresholds=[-5.0, -0.25, 0.25, 5.0],
        use_quantized_grad=quantized,
        boost_from_average=boost_from_average,
        lambda_l2=0.0,
        min_data_in_leaf=5,
    )
    weight = np.random.default_rng(18).uniform(0.1, 3.0, size=1200)
    bst = flc.train(params, flc.Dataset(X, y, weight=weight, params={"device_type": device}), 5)
    tails = bst.predict(X)
    assert tails[:, [0, 3]].max() < 1e-10
    assert np.ptp(tails[:, 1]) > 0.01
    leaves = [tree["num_leaves"] for tree in bst.dump_model()["tree_info"]]
    assert set(leaves[0::4]) == set(leaves[3::4]) == {1}


def test_labels_on_a_threshold_belong_to_its_tail():
    # 0.7 and 0.1 have no exact binary form: labels are single precision, thresholds arrive in double precision
    X, _ = _make_data(n=600)
    y = np.random.default_rng(0).choice([-0.7, -0.1, 0.0, 0.1, 0.7], 600)
    for thresholds in ([-0.7, -0.1, 0.1, 0.7], np.float32([-0.7, -0.1, 0.1, 0.7])):
        bst = _train(X, y, rounds=1, ordinal_thresholds=thresholds)
        tails = bst.predict(X, raw_score=True).mean(axis=0)
        assert np.all(tails > -5.0)  # an empty tail would start at the logit of kEpsilon
        info = bst.ordinal_info()
        np.testing.assert_allclose(np.abs(info["coefficients"]), [0.6, 0.1, 0.1, 0.6], rtol=1e-6)


def test_threshold_choice():
    X, y = _make_data(seed=5)
    ticks = np.unique(y)
    tick = _train(X, y, rounds=1, ordinal_threshold_method="tick")
    np.testing.assert_allclose(tick.ordinal_info()["thresholds"], (ticks[1:] + ticks[:-1]) / 2)
    X, y = _make_data(seed=5, tick=None)
    bst = _train(X, y, rounds=1, ordinal_num_thresholds=8)
    t = bst.ordinal_info()["thresholds"]
    assert 2 <= len(t) <= 8
    assert np.all(np.diff(t) > 0)
    # the innermost thresholds separate zero from the smallest non-zero labels
    np.testing.assert_allclose(t[t > 0][0], y[y > 0].min() / 2)
    np.testing.assert_allclose(t[t <= 0][-1], y[y < 0].max() / 2)
    with pytest.raises(flc.basic.FalcataError, match="ordinal_num_thresholds"):
        _train(X, y, rounds=1, ordinal_threshold_method="tick")
    positive = _train(X, np.abs(y) + 1.0, rounds=1, ordinal_num_thresholds=6).ordinal_info()["thresholds"]
    assert np.all(positive > 0)
    assert 2 <= len(positive) <= 6
    # steps of label weight that all fall into one gap still leave two thresholds
    capped = np.r_[np.arange(19.0), np.full(len(y) - 19, 19.0)].astype(np.float32)
    assert len(_train(X, capped, rounds=1).ordinal_info()["thresholds"]) >= 2
    across = np.resize([-2.0, -1.0, 1.0, 2.0], len(y)).astype(np.float32)
    assert len(_train(X, across, rounds=1, ordinal_num_thresholds=2).ordinal_info()["thresholds"]) == 2


@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
def test_every_cpu_prediction_path_and_reload(tree_mode, tmp_path):
    X, y = _make_data(seed=6)
    bst = _train(X, y, tree_mode=tree_mode)
    p = bst.predict(X)
    path = tmp_path / "model.txt"
    bst.save_model(path)
    loaded = flc.Booster(model_file=path)
    np.testing.assert_array_equal(loaded.predict(X), p)
    np.testing.assert_array_equal(loaded.predict_ordinal_mean(X), bst.predict_ordinal_mean(X))
    np.testing.assert_array_equal(loaded.predict(X, raw_score=True), bst.predict(X, raw_score=True))
    assert loaded.model_to_string() == bst.model_to_string()
    np.testing.assert_array_equal(np.vstack([bst.predict(X[i : i + 1]) for i in range(20)]), p[:20])
    np.testing.assert_array_equal(bst.predict(X.astype(np.float64)), p)
    scipy_sparse = pytest.importorskip("scipy.sparse")
    np.testing.assert_array_equal(bst.predict(scipy_sparse.csr_matrix(X)), p)
    np.testing.assert_array_equal(bst.predict(scipy_sparse.csc_matrix(X)), p)
    np.savetxt(tmp_path / "data.tsv", np.column_stack([y, X]), delimiter="\t", fmt="%.9g")
    np.testing.assert_array_equal(bst.predict(tmp_path / "data.tsv"), p)
    offset = np.full(len(y), 0.3)
    shifted = bst.predict(X, offset=offset)
    np.testing.assert_allclose(
        shifted, _reference_transform(bst.predict(X, raw_score=True) + 0.3, bst.ordinal_info()["thresholds"])
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_metrics_and_early_stopping(device):
    X, y = _make_data(n=3000, seed=7)
    w = np.random.default_rng(1).uniform(0.5, 2.0, len(y)).astype(np.float32)
    ds = {"device_type": device}
    dtrain = flc.Dataset(X[:2000], y[:2000], weight=w[:2000], params=ds)
    dvalid = dtrain.create_valid(X[2000:], y[2000:], weight=w[2000:])
    record = {}
    bst = flc.train(
        _params(device, metric=["ordinal_cdf", "ordinal_rmse"], learning_rate=0.3, first_metric_only=True),
        dtrain,
        200,
        valid_sets=[dvalid],
        callbacks=[flc.record_evaluation(record), flc.early_stopping(5, first_metric_only=True, verbose=False)],
    )
    assert 0 < bst.best_iteration < 200
    result = record["valid_0"]
    assert np.argmin(result["ordinal_cdf"]) + 1 == bst.best_iteration
    best = bst.best_iteration - 1
    target = _tails(y[2000:], bst.ordinal_info()["thresholds"])
    raw = bst.predict(X[2000:], raw_score=True)
    loss = np.logaddexp(0.0, raw) - raw * target
    np.testing.assert_allclose(result["ordinal_cdf"][best], np.average(loss.mean(axis=1), weights=w[2000:]), rtol=1e-6)
    err = bst.predict_ordinal_mean(X[2000:]) - y[2000:]
    np.testing.assert_allclose(result["ordinal_rmse"][best], np.sqrt(np.average(err**2, weights=w[2000:])), rtol=1e-6)
    record = {}
    flc.train(_params(device), dtrain, 1, valid_sets=[dvalid], callbacks=[flc.record_evaluation(record)])
    assert list(record["valid_0"]) == ["ordinal_cdf"]


@_REQUIRES_CUDA
@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
def test_cuda_predictor_matches_cpu(tree_mode):
    X, y = _make_data(seed=8)
    bst = _train(X, y, device="cuda", tree_mode=tree_mode)
    p = bst.predict(X, device="cpu")
    np.testing.assert_array_equal(bst.predict(X, device="cuda", deterministic=True), p)
    np.testing.assert_allclose(bst.predict(X, device="cuda"), p, rtol=1e-12)
    cpu = _train(X, y, tree_mode=tree_mode)
    np.testing.assert_allclose(cpu.predict(X), p, atol=0.05)
    cp = pytest.importorskip("cupy")
    device_p = bst.predict(cp.asarray(X))
    np.testing.assert_allclose(cp.asnumpy(device_p), p, rtol=1e-12)
    mean = bst.predict_ordinal_mean(cp.asarray(X))
    assert isinstance(mean, cp.ndarray)
    np.testing.assert_allclose(cp.asnumpy(mean), bst.predict_ordinal_mean(X, device="cpu"), rtol=1e-11, atol=1e-12)
    single = bst._ordinal_expected_value(bst.predict(cp.asarray(X)).astype(cp.float32))
    np.testing.assert_allclose(cp.asnumpy(single), cp.asnumpy(mean), rtol=1e-5, atol=1e-5)


@_REQUIRES_CUDA
def test_cuda_ensemble_predictions_match_cpu():
    X, y = _make_data(seed=12)
    boosters = [
        _train(X, y, rounds=6, device="cuda", ordinal_num_thresholds=20, seed=s, bagging_fraction=0.7, bagging_freq=1)
        for s in (1, 2)
    ]
    expected = flc.predict_many(boosters, X, device="cpu")
    for i, result in enumerate(flc.predict_many(boosters, X, device="cuda")):
        np.testing.assert_allclose(result, expected[i], rtol=1e-12)
    kwargs = {"virtual_ensembles_count": 3, "predict_type": "virt_ensembles"}
    members = boosters[0].predict_virtual_ensemble(X, device="cpu", **kwargs)
    np.testing.assert_allclose(boosters[0].predict_virtual_ensemble(X, device="cuda", **kwargs), members, rtol=1e-12)


def test_sklearn_regressor_predicts_the_mean():
    X, y = _make_data(seed=9)
    model = flc.FalcataRegressor(objective="ordinal_cdf", n_estimators=10, device_type="cpu", verbose=-1).fit(X, y)
    pred = model.predict(X)
    np.testing.assert_array_equal(pred, model.booster_.predict_ordinal_mean(X))
    assert model.predict(X, raw_score=True).shape == (len(y), len(model.booster_.ordinal_info()["thresholds"]))
    assert model.score(X, y) > 0.0
    model.set_params(compression="optimal").fit(X, y)
    assert model._compressed_model is not None
    np.testing.assert_allclose(model.predict(X), pred, rtol=1e-12, atol=1e-12)
    assert model.predict(X, raw_score=True).ndim == 2


def test_continue_and_refit_keep_the_thresholds():
    X, y = _make_data(seed=10, tick=None)
    first = _train(X[:700], y[:700], rounds=4, ordinal_num_thresholds=6)
    thresholds = first.ordinal_info()["thresholds"]
    with pytest.raises(flc.basic.FalcataError, match="ordinal_thresholds"):
        first.reset_parameter({"ordinal_thresholds": [-1.0, 1.0]})  # first has no training data any more
    more = flc.train(
        _params(ordinal_num_thresholds=6, ordinal_thresholds=[]), flc.Dataset(X[700:], y[700:]), 4, init_model=first
    )
    np.testing.assert_array_equal(more.ordinal_info()["thresholds"], thresholds)
    assert more.current_iteration() == 8
    refit = first.refit(X[700:], y[700:])
    np.testing.assert_array_equal(refit.ordinal_info()["thresholds"], thresholds)
    with pytest.raises(flc.basic.FalcataError, match="ordinal_thresholds"):
        flc.train(
            _params(ordinal_thresholds=(thresholds * 1.5).tolist()),
            flc.Dataset(X[700:], y[700:]),
            2,
            init_model=first,
        )
    outputs = len(thresholds)
    custom = {**_params(), "objective": lambda preds, _: (preds, np.ones_like(preds)), "num_class": outputs}
    with pytest.raises(flc.basic.FalcataError, match="ordinal_cdf"):
        flc.train(custom, flc.Dataset(X[700:], y[700:]), 2, init_model=first)


def _bin_means(bst):
    line = next(row for row in bst.model_to_string().splitlines() if row.startswith("objective="))
    return np.array([float(v) for v in line.split("bin_means:")[1].split(" ")[0].split(",")])


def test_refit_blends_the_bin_means():
    X, y = _make_data(n=900, seed=15)
    params = _params(ordinal_thresholds=[-1.25, -0.25, 0.25, 1.25])
    first = flc.train(params, flc.Dataset(X, y), 4)
    old = _bin_means(first)
    new_y = np.where(y > 1.25, 0.5, y)  # no label in the last bin
    label_means = _bin_means(flc.train(params, flc.Dataset(X, new_y), 1))
    assert not np.allclose(label_means[1:4], old[1:4])
    for decay in (0.0, 0.25, 1.0):
        refit = first.refit(X, new_y, decay_rate=decay)
        expected = decay * old + (1.0 - decay) * label_means
        expected[4] = old[4]
        np.testing.assert_allclose(_bin_means(refit), expected, rtol=1e-12, atol=1e-15)
        if decay == 1.0:
            # refit rounds the leaf values once more
            np.testing.assert_array_equal(_bin_means(refit), old)
            np.testing.assert_allclose(
                refit.predict_ordinal_mean(X), first.predict_ordinal_mean(X), rtol=1e-12, atol=1e-14
            )
        # a parameter reset rebuilds the objective from the labels, but keeps the means
        refit.reset_parameter({"boost_from_average": False})
        np.testing.assert_allclose(_bin_means(refit), expected, rtol=1e-12, atol=1e-15)


def test_bin_means_do_not_depend_on_a_reload():
    X, y = _make_data(n=900, seed=15)
    params = _params(ordinal_thresholds=[-1.25, -0.25, 0.25, 1.25])
    new = 0.5 * y
    refit = flc.train(params, flc.Dataset(X, y), 4).refit(X, new, decay_rate=0.5)
    reloaded = flc.Booster(model_str=refit.model_to_string())
    expected = _bin_means(flc.train(params, flc.Dataset(X, new), 1))
    filled = np.isin(np.arange(5), np.searchsorted(params["ordinal_thresholds"], new))
    expected = np.where(filled, expected, _bin_means(refit))
    for start in (refit, reloaded):  # the labels are those of the refit, but this is continued training
        more = flc.train(params, flc.Dataset(X, new), 2, init_model=start)
        np.testing.assert_allclose(_bin_means(more), expected, rtol=1e-12, atol=1e-15)


def _refit_in_place(bst, X):
    """FLC_BoosterRefit on the Booster itself. Booster.refit works on a new one."""
    leaves = np.ascontiguousarray(bst.predict(X, pred_leaf=True), dtype=np.int32)
    flc.basic._safe_call(
        flc.basic._LIB.FLC_BoosterRefit(
            bst._handle,
            leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(leaves.shape[0]),
            ctypes.c_int32(leaves.shape[1]),
        )
    )


@pytest.mark.parametrize("change", ["none", "same labels", "same weights", "parameters", "same data"])
def test_refit_in_place_after_continued_training(change):
    X, y = _make_data(n=900, seed=15)
    params = _params(ordinal_thresholds=[-1.25, -0.25, 0.25, 1.25], refit_decay_rate=1.0)
    label = np.float32(0.9 * y)
    first = flc.train(params, flc.Dataset(X, y), 2).refit(X, 0.6 * y, decay_rate=0.5)
    ds = flc.Dataset(X, label, free_raw_data=False)
    more = flc.train(params, ds, 2, init_model=first, keep_training_booster=True)
    before = _bin_means(more)
    assert not np.allclose(before, _bin_means(first))
    if change == "same labels":
        ds.set_label(label)
    elif change == "same weights":
        ds.set_weight(np.ones(900))
    elif change == "parameters":
        more.reset_parameter({"boost_from_average": False})
    elif change == "same data":
        other = flc.Dataset(X, label, reference=ds).construct()
        flc.basic._safe_call(flc.basic._LIB.FLC_BoosterResetTrainingData(more._handle, other._handle))
    _refit_in_place(more, X)
    np.testing.assert_allclose(_bin_means(more), before, rtol=1e-12)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("decay_rate", [0.0, 0.9, 1.0])
@pytest.mark.parametrize("thresholds", [None, [-1.25, -0.25, 0.25, 1.25]])
@pytest.mark.parametrize("dense", [True, False])
def test_refit_many_matches_separate_refits(device, decay_rate, thresholds, dense):
    X, y = _make_data(n=900, seed=19)
    X_new, y_new = _make_data(n=700, seed=20)
    params = _params(device)
    if thresholds is not None:
        params["ordinal_thresholds"] = thresholds
    if device == "cuda":
        params["cuda_plan"] = "auto,nonquant_deterministic:on"
    bst = flc.train(params, flc.Dataset(X, y), 4)
    # new automatic thresholds would differ for each of these
    targets = [y_new, 0.3 * y_new, np.abs(y_new) + 0.1]
    weight = np.random.default_rng(21).uniform(0.1, 3.0, size=700)
    data = X_new if dense else scipy.sparse.csr_matrix(X_new)
    refitted = bst.refit_many(data, targets, decay_rate=decay_rate, weight=weight)
    rtol = 0 if device == "cpu" else 1e-9
    for target, got in zip(targets, refitted, strict=True):
        expected = bst.refit(data, target, decay_rate=decay_rate, weight=weight)
        info, expected_info = got.ordinal_info(), expected.ordinal_info()
        np.testing.assert_array_equal(info["thresholds"], bst.ordinal_info()["thresholds"])
        np.testing.assert_array_equal(info["thresholds"], expected_info["thresholds"])
        np.testing.assert_array_equal(info["coefficients"], expected_info["coefficients"])
        np.testing.assert_array_equal(_bin_means(got), _bin_means(expected))
        np.testing.assert_allclose(
            got.trees_to_dataframe()["value"], expected.trees_to_dataframe()["value"], rtol=rtol, atol=rtol
        )
        np.testing.assert_allclose(got.predict_ordinal_mean(X), expected.predict_ordinal_mean(X), rtol=rtol, atol=rtol)
        if device == "cpu":
            assert got.model_to_string() == expected.model_to_string()
    if decay_rate == 1.0:
        np.testing.assert_allclose(_bin_means(refitted[1]), _bin_means(bst), rtol=1e-12)
    else:
        assert not np.allclose(_bin_means(refitted[0]), _bin_means(refitted[1]))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
def test_training_goes_on_after_refit_many_on_the_same_dataset(device, tree_mode):
    X, y = _make_data(n=900, seed=22)
    params = _params(device, tree_mode=tree_mode)
    if device == "cuda":
        params["cuda_plan"] = "auto,nonquant_deterministic:on"
    ds_params = {"device_type": device}

    def train(refit_between):
        ds = flc.Dataset(X, y, params=ds_params)
        bst = flc.train(params, ds, 2, keep_training_booster=True)
        if refit_between:
            scalar = flc.train(_params(device), flc.Dataset(X, y, params=ds_params), 2)
            targets = np.stack([0.5 * y, -y]).astype(np.float32)
            handles = (ctypes.c_void_p * 2)()
            rows = np.ascontiguousarray(X, dtype=np.float64)
            flc.basic._safe_call(
                flc.basic._LIB.FLC_BoosterRefitManyForMat(
                    scalar._handle,
                    rows.ctypes.data_as(ctypes.c_void_p),
                    ctypes.c_int(1),
                    ctypes.c_int32(rows.shape[0]),
                    ctypes.c_int32(rows.shape[1]),
                    ctypes.c_int(1),
                    b"",
                    ds._handle,
                    flc.basic._c_str(flc.basic._param_dict_to_str(_params(device))),
                    targets.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_int32(2),
                    handles,
                )
            )
            for handle in handles:
                flc.basic._safe_call(flc.basic._LIB.FLC_BoosterFree(ctypes.c_void_p(handle)))
        for _ in range(2):
            bst.update()
        return bst.model_to_string()

    assert train(True) == train(False)


@pytest.mark.parametrize("device", _DEVICES)
def test_refit_fills_a_tail_that_was_empty_in_training(device):
    X, _ = _make_data(n=1500, seed=25)
    label = (X[:, 0] > 0).astype(np.float32)
    new_label = label.copy()
    new_label[:300] = 2
    params = _params(device, ordinal_thresholds=[0.5, 1.5])
    bst = flc.train(params, flc.Dataset(X, label, params={"device_type": device}), 30)
    separate = bst.refit(X, new_label, decay_rate=0.0)
    for refitted in (separate, bst.refit_many(X, [label, new_label], decay_rate=0.0)[1]):
        assert refitted.predict(X)[:, 1].mean() == pytest.approx(0.2, abs=0.02)


def test_refit_many_refuses_vector_leaves():
    X, y = _make_data(n=600, seed=23)
    bst = flc.train(_params(tree_mode="vector_leaf"), flc.Dataset(X, y), 2)
    with pytest.raises(flc.basic.FalcataError, match="unsupported for vector-leaf"):
        bst.refit_many(X, [y, 2 * y])


def test_shap_explanation_of_the_regressor_adds_up_to_the_raw_scores():
    pytest.importorskip("shap")
    X, y = _make_data(n=600, seed=24)
    model = flc.FalcataRegressor(**_params(), n_estimators=3).fit(X, y)
    explanation = model.shap_explanation(X[:50])
    np.testing.assert_allclose(
        explanation.values.sum(axis=1) + explanation.base_values, model.predict(X[:50], raw_score=True), atol=1e-9
    )


@pytest.mark.parametrize("train_again", [False, True])
def test_refit_in_place_after_a_rollback(train_again):
    X, y = _make_data(n=900, seed=15)
    ds = flc.Dataset(X, y, free_raw_data=False)
    params = _params(ordinal_thresholds=[-1.25, -0.25, 0.25, 1.25], refit_decay_rate=1.0, metric="ordinal_rmse")
    bst = flc.train(params, ds, 3, keep_training_booster=True)
    old = _bin_means(bst)
    ds.set_label(np.float32(0.6 * y))
    bst.eval_train()  # rebuilds the objective with the new labels
    new = _bin_means(bst)
    assert not np.allclose(old, new)
    bst.rollback_one_iter()
    if train_again:  # as many trees as before, but one round has seen the new labels
        bst.update()
    _refit_in_place(bst, X)
    np.testing.assert_allclose(_bin_means(bst), new if train_again else old, rtol=1e-12)


def test_continue_with_more_thresholds_than_would_be_chosen():
    X, y = _make_data(n=900, seed=15)
    params = _params(tree_mode="vector_leaf", sketch_outputs=8)
    first = flc.train({**params, "ordinal_num_thresholds": 8}, flc.Dataset(X, y), 2)
    outputs = len(first.ordinal_info()["thresholds"])
    assert outputs > 4
    given = first.ordinal_info()["thresholds"].tolist()
    chosen = flc.train({**params, "ordinal_num_thresholds": 4}, flc.Dataset(X, y), 2, init_model=first)
    explicit = flc.train({**params, "ordinal_thresholds": given}, flc.Dataset(X, y), 2, init_model=first)
    np.testing.assert_array_equal(chosen.predict(X), explicit.predict(X))


def test_a_spike_with_nearly_all_the_weight():
    X, _ = _make_data(n=1010, seed=15)
    y = np.resize(np.arange(101.0), 1010)
    weight = np.where(y == 1.0, 1e20, 1.0)
    bst = flc.train(_params(), flc.Dataset(X, y, weight=weight), 1)
    assert len(bst.ordinal_info()["thresholds"]) >= 14


def test_continued_training_refuses_a_composite():
    X, y = _make_data(n=300, seed=15)
    params = {"objective": "regression", "device_type": "cpu", "verbose": -1}
    composite = flc.Booster.create_composite_additive(None, flc.train(params, flc.Dataset(X, y), 2))
    with pytest.raises(flc.basic.FalcataError, match="composite"):
        flc.train(params, flc.Dataset(X, y), 2, init_model=composite)


def test_continued_training_takes_the_new_bin_means():
    X, y = _make_data(n=900, seed=15)
    params = _params(ordinal_thresholds=[-1.25, -0.25, 0.25, 1.25])
    first = flc.train(params, flc.Dataset(X, y), 4)
    new_y = np.where(y > 1.25, 0.5, y)
    expected = _bin_means(flc.train(params, flc.Dataset(X, new_y), 1))
    expected[4] = _bin_means(first)[4]  # no new labels there
    for tree_mode in ("scalar", "vector_leaf"):
        start = flc.train({**params, "tree_mode": tree_mode}, flc.Dataset(X, y), 4)
        more = flc.train({**params, "tree_mode": tree_mode}, flc.Dataset(X, new_y), 2, init_model=start)
        np.testing.assert_allclose(_bin_means(more), expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("spike", [0.01, 1.0, 100.0])
@pytest.mark.parametrize("sides", ["above", "below", "both"])
def test_a_heavy_label_costs_one_threshold_step(spike, sides):
    rng = np.random.default_rng(16)
    X = rng.normal(size=(4000, 6))
    spread = np.exp(rng.normal(size=4000)) * {"above": 1.0, "below": -1.0, "both": rng.choice([-1.0, 1.0], 4000)}[sides]
    y = np.where(rng.random(4000) < 0.12, spike + spread, spike)
    thresholds = _train(X, y, rounds=1).ordinal_info()["thresholds"]
    assert 14 <= len(thresholds) <= 16
    # the spike is alone in its bin or shares it with less than one step of the other labels
    others = np.float32(y)[np.float32(y) != np.float32(spike)]
    counts = np.histogram(others, np.r_[-np.inf, thresholds, np.inf])[0]
    assert counts.max() <= 2.5 * len(others) / 16


def test_inconsistent_outputs_become_a_distribution():
    # thresholds next to zero in dense data: separately fitted tails can add up to more than 1
    rng = np.random.default_rng(3)
    X = rng.normal(size=(600, 3)).astype(np.float32)
    y = rng.integers(-1, 2, 600).astype(np.float32)
    bst = _train(X, y, rounds=60, learning_rate=0.3, min_data_in_leaf=1)
    raw = bst.predict(X, raw_score=True)
    assert (1.0 / (1.0 + np.exp(-raw))).sum(axis=1).max() > 1.0
    assert bst.predict(X).sum(axis=1).max() <= 1.0 + 1e-15
    mean = bst.predict_ordinal_mean(X)
    assert mean.min() >= -1.0
    assert mean.max() <= 1.0


def test_sketch_outputs_above_the_chosen_thresholds():
    X, _ = _make_data(n=600)
    y = np.resize([-1.0, 0.0, 1.0], 600).astype(np.float32)
    bst = _train(X, y, rounds=2, tree_mode="vector_leaf", sketch_method="random_sample", sketch_outputs=4)
    assert bst.predict(X).shape == (600, 2)
    # two thresholds are chosen, whatever the largest allowed number is
    bst = _train(X, y, rounds=2, tree_mode="vector_leaf", sketch_method="none", ordinal_num_thresholds=32)
    assert bst.predict(X).shape == (600, 2)


def test_continue_with_clamped_sketch_outputs():
    X, _ = _make_data(n=600, seed=9)
    y = np.random.default_rng(9).integers(0, 3, 600).astype(np.float64)
    params = _params(tree_mode="vector_leaf", sketch_method="random_sample", sketch_outputs=4)
    first = flc.train(params, flc.Dataset(X, y), 2)
    assert flc.train(params, flc.Dataset(X, y), 2, init_model=first).current_iteration() == 4


def test_label_changes_after_training_started():
    X, y = _make_data(n=600, seed=12)
    for tree_mode in ("scalar", "vector_leaf"):
        ds = flc.Dataset(X, y)
        bst = flc.Booster(_params(ordinal_thresholds=[-1.0, 0.25, 1.0], tree_mode=tree_mode), ds)
        bst.update()
        before = bst.ordinal_info()["coefficients"]
        ds.set_field("era", np.repeat(np.arange(6), 100))  # does not change the interval widths
        bst.update()
        ds.set_label(2 * y)
        if tree_mode == "vector_leaf":
            with pytest.raises(flc.basic.FalcataError, match="vector_leaf"):
                bst.update()
            with pytest.raises(flc.basic.FalcataError, match="vector_leaf"):
                bst.reset_parameter({"boost_from_average": True})
        else:
            bst.update()
            assert not np.array_equal(bst.ordinal_info()["coefficients"], before)


@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
def test_partial_dependence_has_every_output(tree_mode):
    X, y = _make_data(n=600, seed=13)
    bst = _train(X, y, rounds=2, tree_mode=tree_mode)
    values = flc.explain.partial_dependence(bst, [0], X, device="cpu")["average"]
    assert values.shape[0] == len(bst.ordinal_info()["thresholds"])


def test_num_class_with_chosen_thresholds():
    X, _ = _make_data(n=600, seed=9)
    y = np.random.default_rng(9).integers(0, 3, 600).astype(np.float64)
    params = {"tree_mode": "vector_leaf", "sketch_method": "none", "sketch_outputs": 2}
    assert _train(X, y, rounds=2, **params).predict(X).shape == (600, 2)
    assert _train(X, y, rounds=2, num_class=2, **params).predict(X).shape == (600, 2)
    with pytest.raises(flc.basic.FalcataError, match="sketch_outputs"):
        _train(X, y, rounds=2, **{**params, "sketch_outputs": 3})
    with pytest.raises(flc.basic.FalcataError, match="num_class"):
        _train(X, y, rounds=2, num_class=16)


def test_fold_members_with_explicit_thresholds():
    X, y = _make_data(n=900, seed=14)
    thresholds = [-1.0, -0.25, 0.25, 1.0]
    params = _params(ordinal_thresholds=thresholds)
    folds = (np.arange(900) % 3).astype(np.uint8)
    res = flc.ensemble.train_fold_members(
        train_set=flc.Dataset(X, y, params={"device_type": "cpu"}).construct(),
        base_params=params,
        member_overrides=[{"seed": 0}] * 3,
        member_fold_ids=[0, 1, 2],
        member_max_iterations=[5] * 3,
        member_early_stopping_rounds=[0] * 3,
        member_oof_groups=[0] * 3,
        num_oof_groups=1,
        fold_ids=folds,
        num_boost_round=5,
        early_stopping_rounds=0,
        return_oof=True,
    )
    oof = np.asarray(res["oof_predictions"])
    assert oof.size == 900 * len(thresholds)
    assert np.all(np.isfinite(oof))
    params.pop("ordinal_thresholds")
    with pytest.raises(ValueError, match="ordinal_thresholds"):
        flc.ensemble.train_fold_members(
            train_set=flc.Dataset(X, y, params={"device_type": "cpu"}).construct(),
            base_params=params,
            member_overrides=[{"seed": 0}] * 3,
            member_fold_ids=[0, 1, 2],
            member_max_iterations=[5] * 3,
            member_early_stopping_rounds=[0] * 3,
            member_oof_groups=[0] * 3,
            num_oof_groups=1,
            fold_ids=folds,
            num_boost_round=5,
            early_stopping_rounds=0,
        )


@pytest.mark.parametrize("objective", ["ordinal_cdf", "ordinal", "Ordinal_Regression"])
def test_classifier_refuses_the_objective(objective):
    X, _ = _make_data(n=300, seed=3)
    y = np.arange(300) % 3
    clf = flc.FalcataClassifier(objective=objective, ordinal_thresholds=[0.25, 0.75, 1.5], n_estimators=2)
    with pytest.raises(ValueError, match="FalcataRegressor"):
        clf.fit(X, y)


def test_row_mult_is_refused():
    X, y = _make_data(n=300)
    with pytest.raises(flc.basic.FalcataError, match="row_mult"):
        flc.train(_params(), flc.Dataset(X, y), 1, row_mult=np.ones(300, dtype=np.uint8))


@pytest.mark.parametrize("device", _DEVICES)
def test_validation_metric_follows_new_training_data(device):
    X, y = _make_data(n=1200, seed=13)
    ds = {"device_type": device}
    dtrain = flc.Dataset(X, y, params=ds)
    dvalid = dtrain.create_valid(X, y)
    bst = flc.Booster(_params(device, metric="ordinal_rmse", ordinal_thresholds=[-1.0, 0.25, 1.0]), dtrain)
    bst.add_valid(dvalid, "v")
    bst.update()
    bst.eval_valid()
    bst.update(train_set=dtrain.create_valid(X, 2 * y))
    expected = np.sqrt(np.mean((bst.predict_ordinal_mean(X) - y) ** 2))
    np.testing.assert_allclose(bst.eval_valid()[0][2], expected, rtol=1e-6)


@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
def test_reset_parameter(tree_mode):
    X, y = _make_data(seed=11)
    params = _params(ordinal_thresholds=[-1.0, 0.25, 1.0], tree_mode=tree_mode, metric="None")
    bst = flc.Booster(params, flc.Dataset(X, y))
    bst.update()
    bst.reset_parameter({"learning_rate": 0.01})
    bst.update()
    assert bst.predict(X).shape == (len(y), 3)
    with pytest.raises(flc.basic.FalcataError, match="ordinal_thresholds"):
        bst.reset_parameter({"ordinal_thresholds": [-1.0, 0.25, 2.0]})
    with pytest.raises(flc.basic.FalcataError, match="ordinal_cdf"):
        bst.reset_parameter({"objective": "multiclassova", "num_class": 3, "metric": "None"})
    bst.update()
    np.testing.assert_array_equal(bst.ordinal_info()["thresholds"], [-1.0, 0.25, 1.0])


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"ordinal_thresholds": [1.0]}, "at least 2"),
        ({"ordinal_thresholds": [1.0, 0.5]}, "strictly ascending"),
        ({"ordinal_thresholds": [0.5, 0.5]}, "strictly ascending"),
        ({"ordinal_thresholds": [0.5, 1.0], "num_class": 3}, "num_class"),
        ({"monotone_constraints": [1, 0, 0, 0, 0, 0]}, "monotone_constraints"),
        ({"ordinal_threshold_method": "nope"}, "ordinal_threshold_method"),
        ({"sigmoid": 2.0}, "sigmoid"),
        ({"metric": "l2"}, "ordinal_cdf"),
    ],
)
def test_bad_parameters(params, match):
    X, y = _make_data(n=200)
    with pytest.raises(flc.basic.FalcataError, match=match):
        _train(X, y, rounds=1, **params)


def test_bad_labels_and_other_objectives():
    X, y = _make_data(n=200)
    with pytest.raises(flc.basic.FalcataError, match="3 distinct"):
        _train(X, (y > 0).astype(np.float32), rounds=1)
    bad = y.copy()
    bad[3] = np.nan
    with pytest.raises(flc.basic.FalcataError, match="finite|NaN"):
        _train(X, bad, rounds=1)
    l2 = flc.train({**_params(), "objective": "regression"}, flc.Dataset(X, y), 1)
    assert l2.ordinal_info() is None
    with pytest.raises(flc.basic.FalcataError, match="not ordinal_cdf"):
        l2._ordinal_expected_value(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="ordinal_cdf"):
        l2.predict_ordinal_mean(X)
    with pytest.raises(ValueError, match="raw_score"):
        _train(X, y, rounds=1).predict_ordinal_mean(X, raw_score=True)


@pytest.mark.parametrize("method", ["export_onnx", "export_treelite_json", "export_pmml"])
def test_exporters_refuse(method, tmp_path):
    X, y = _make_data(n=400)
    bst = _train(X, y, rounds=2)
    with pytest.raises(flc.basic.FalcataError, match="ordinal_cdf|output transform|objective"):
        getattr(bst, method)(tmp_path / "out")


def test_differential_fuzz():
    """Fixed-seed sweep: transform, expected value, reload and single-row predictions on random problems."""
    for seed in range(25):
        rng = np.random.default_rng(1000 + seed)
        X, y = _make_data(n=int(rng.integers(150, 500)), seed=seed, tick=[None, 0.5, 0.25][seed % 3])
        y = (y * rng.choice([1.0, 1e-3, 1e4])).astype(np.float32)
        if seed % 4 == 1:
            y = np.abs(y)
        elif seed % 4 == 2:
            y = -np.abs(y)
        w = rng.uniform(0.0, 2.0, len(y)).astype(np.float32) if seed % 2 else None
        bst = _train(
            X,
            y,
            rounds=3,
            weight=w,
            tree_mode=["scalar", "vector_leaf"][int(rng.integers(2))],
            ordinal_num_thresholds=int(rng.integers(3, 14)),
            ordinal_threshold_method="quantile",
        )
        t = bst.ordinal_info()["thresholds"]
        p = bst.predict(X)
        np.testing.assert_allclose(p, _reference_transform(bst.predict(X, raw_score=True), t), rtol=1e-12)
        weights = np.ones(len(y)) if w is None else w.astype(np.float64)
        scale = np.abs(y).max()
        np.testing.assert_allclose(
            bst.predict_ordinal_mean(X), _reference_mean(p, t, y, weights), rtol=1e-9, atol=1e-9 * scale
        )
        loaded = flc.Booster(model_str=bst.model_to_string())
        np.testing.assert_array_equal(loaded.predict_ordinal_mean(X[:1]), bst.predict_ordinal_mean(X)[:1])


@_REQUIRES_CUDA
@pytest.mark.parametrize("method", ["auto", "tick", "quantile"])
@pytest.mark.parametrize("weighted", [False, True])
def test_cuda_threshold_and_bin_mean_parity_no_warning(method, weighted, capfd):
    X, y = _make_data(n=2500, seed=31, tick=0.5 if method == "tick" else None)
    w = np.random.default_rng(32).uniform(0.0, 3.0, len(y)).astype(np.float32) if weighted else None
    params_cpu = _params("cpu", ordinal_threshold_method=method, ordinal_num_thresholds=12)
    # verbose=0 enables Warning-level logs so a CPU-fallback warning would be captured
    params_gpu = _params("cuda", ordinal_threshold_method=method, ordinal_num_thresholds=12, verbose=0)
    bst_cpu = flc.Booster(params_cpu, flc.Dataset(X, y, weight=w, params={"device_type": "cpu"}).construct())
    capfd.readouterr()
    bst_gpu = flc.Booster(params_gpu, flc.Dataset(X, y, weight=w, params={"device_type": "cuda"}).construct())
    out_err = capfd.readouterr()
    assert "chooses its thresholds from the labels on the CPU" not in (out_err.out + out_err.err)
    info_cpu = bst_cpu.ordinal_info()
    info_gpu = bst_gpu.ordinal_info()
    np.testing.assert_array_equal(info_gpu["thresholds"], info_cpu["thresholds"])
    np.testing.assert_allclose(info_gpu["coefficients"], info_cpu["coefficients"], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(info_gpu["center"], info_cpu["center"], rtol=1e-11, atol=1e-12)


@_REQUIRES_CUDA
@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
@pytest.mark.parametrize("num_thresholds", [8, 72])
def test_cuda_predict_ordinal_mean_host_sparse_and_device_parity(tree_mode, num_thresholds):
    if tree_mode == "vector_leaf" and num_thresholds > 16:
        pytest.skip("vector_leaf without sketch supports at most 16 targets")
    X, y = _make_data(n=1200, seed=41, tick=None)
    bst = _train(X, y, rounds=8, device="cuda", tree_mode=tree_mode, ordinal_num_thresholds=num_thresholds)
    ref = bst.predict_ordinal_mean(X, device="cpu")
    np.testing.assert_allclose(bst.predict_ordinal_mean(X, device="cuda"), ref, rtol=1e-11, atol=1e-12)
    np.testing.assert_array_equal(bst.predict_ordinal_mean(X, device="cuda", deterministic=True), ref)
    np.testing.assert_allclose(
        bst.predict_ordinal_mean(X.astype(np.float64), device="cuda"), ref, rtol=1e-11, atol=1e-12
    )
    np.testing.assert_allclose(
        bst.predict_ordinal_mean(np.asfortranarray(X), device="cuda"), ref, rtol=1e-11, atol=1e-12
    )
    csr = scipy.sparse.csr_matrix(X)
    csc = scipy.sparse.csc_matrix(X)
    np.testing.assert_allclose(bst.predict_ordinal_mean(csr, device="cuda"), ref, rtol=1e-11, atol=1e-12)
    np.testing.assert_array_equal(bst.predict_ordinal_mean(csr, device="cuda", deterministic=True), ref)
    np.testing.assert_allclose(bst.predict_ordinal_mean(csc, device="cuda"), ref, rtol=1e-11, atol=1e-12)
    try:
        import pyarrow as pa  # noqa: PLC0415
    except ImportError:
        pa = None
    if pa is not None:
        tbl = pa.table({f"f{i}": X[:, i] for i in range(X.shape[1])})
        np.testing.assert_allclose(bst.predict_ordinal_mean(tbl, device="cuda"), ref, rtol=1e-11, atol=1e-12)
        np.testing.assert_array_equal(bst.predict_ordinal_mean(tbl, device="cuda", deterministic=True), ref)
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        torch = None
    if torch is not None and torch.cuda.is_available():
        tx = torch.as_tensor(X, device="cuda")
        t_out = bst.predict_ordinal_mean(tx)
        assert t_out.is_cuda
        np.testing.assert_allclose(t_out.cpu().numpy(), ref, rtol=1e-11, atol=1e-12)
    # FalcataRegressor routes to fused predict_ordinal_mean on CUDA (and preserves offset on device arrays)
    reg = flc.FalcataRegressor(
        objective="ordinal_cdf",
        device_type="cuda",
        tree_mode=tree_mode,
        ordinal_num_thresholds=min(num_thresholds, 12),
        n_estimators=6,
        verbose=-1,
    ).fit(X, y)
    np.testing.assert_allclose(reg.predict(X, device="cuda"), reg.predict(X, device="cpu"), rtol=1e-11, atol=1e-12)
    if torch is not None and torch.cuda.is_available():
        tx = torch.as_tensor(X, device="cuda")
        to = torch.full((len(X),), 0.25, dtype=torch.float64, device="cuda")
        reg_off_dev = reg.predict(tx, offset=to)
        reg_off_host = reg.predict(X, offset=np.full(len(X), 0.25), device="cpu")
        np.testing.assert_allclose(reg_off_dev.cpu().numpy(), reg_off_host, rtol=1e-10, atol=1e-11)


@_REQUIRES_CUDA
def test_cuda_predict_ordinal_mean_multichunk_subprocess():
    """Verify multi-chunk lane pipelining using the real FALCATA_DEBUG=predict_chunk_rows knob."""
    code = (
        "import numpy as np, scipy.sparse, falcata as flc\n"
        "rng = np.random.default_rng(77)\n"
        "X = rng.normal(size=(1200, 6)).astype(np.float32)\n"
        "y = rng.standard_t(df=3.0, size=1200).astype(np.float32)\n"
        "bst = flc.train({'objective': 'ordinal_cdf', 'device_type': 'cuda', 'ordinal_num_thresholds': 10, 'verbose': -1, 'seed': 1}, "
        "flc.Dataset(X, y, params={'device_type': 'cuda'}), 5)\n"
        "ref = bst.predict_ordinal_mean(X, device='cpu')\n"
        "got = bst.predict_ordinal_mean(X, device='cuda')\n"
        "assert bst.cuda_predict_stats['num_chunks'] > 1, bst.cuda_predict_stats\n"
        "np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12)\n"
        "got_det = bst.predict_ordinal_mean(X, device='cuda', deterministic=True)\n"
        "assert bst.cuda_predict_stats['num_chunks'] > 1, bst.cuda_predict_stats\n"
        "np.testing.assert_array_equal(got_det, ref)\n"
        "got_csr = bst.predict_ordinal_mean(scipy.sparse.csr_matrix(X), device='cuda', deterministic=True)\n"
        "assert bst.cuda_predict_stats['num_chunks'] > 1, bst.cuda_predict_stats\n"
        "np.testing.assert_array_equal(got_csr, ref)\n"
    )
    env = {**os.environ, "FALCATA_DEBUG": "predict_chunk_rows=173"}
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"


@_REQUIRES_CUDA
@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
def test_cuda_pdp_brute_raw_score_false_ordinal_and_rowwise_objectives(tree_mode):
    X, y = _make_data(n=1000, seed=51, tick=None)
    w = np.random.default_rng(52).uniform(0.2, 3.0, len(y)).astype(np.float64)
    grid_1d = [np.linspace(-2.0, 2.0, 7)]
    grid_2d = [np.linspace(-1.5, 1.5, 4), np.linspace(-1.5, 1.5, 3)]

    bst_ord = _train(X, y, rounds=8, device="cuda", tree_mode=tree_mode, ordinal_num_thresholds=10)
    for feats, grid, sw in [([0], grid_1d, None), ([0, 1], grid_2d, w)]:
        pdp_cpu = flc.partial_dependence(
            bst_ord, feats, X=X, grid_values=grid, sample_weight=sw, method="brute", raw_score=False, device="cpu"
        )
        pdp_gpu = flc.partial_dependence(
            bst_ord, feats, X=X, grid_values=grid, sample_weight=sw, method="brute", raw_score=False, device="cuda"
        )
        np.testing.assert_allclose(pdp_gpu["average"], pdp_cpu["average"], rtol=1e-11, atol=1e-12)

    # multi_quantile with quantile_non_crossing=True (kSortQuantiles)
    bst_mq = flc.train(
        {
            "objective": "multi_quantile",
            "quantile_alpha": [0.1, 0.25, 0.5, 0.75, 0.9],
            "quantile_non_crossing": True,
            "tree_mode": tree_mode,
            "device_type": "cuda",
            "num_leaves": 15,
            "verbose": -1,
            "seed": 53,
        },
        flc.Dataset(X, y, params={"device_type": "cuda"}),
        8,
    )
    mq_cpu = flc.partial_dependence(
        bst_mq, [0], X=X, grid_values=grid_1d, method="brute", raw_score=False, device="cpu"
    )
    mq_gpu = flc.partial_dependence(
        bst_mq, [0], X=X, grid_values=grid_1d, method="brute", raw_score=False, device="cuda"
    )
    np.testing.assert_allclose(mq_gpu["average"], mq_cpu["average"], rtol=1e-11, atol=1e-12)

    if tree_mode == "scalar":
        # distributional (kDistributional) & rmse_with_uncertainty (kMeanVariance)
        for extra in (
            {"objective": "distributional", "dist_family": "student_t"},
            {"objective": "rmse_with_uncertainty"},
        ):
            bst_other = flc.train(
                {**extra, "device_type": "cuda", "num_leaves": 15, "verbose": -1, "seed": 54},
                flc.Dataset(X, y, params={"device_type": "cuda"}),
                6,
            )
            c_res = flc.partial_dependence(
                bst_other, [0], X=X, grid_values=grid_1d, method="brute", raw_score=False, device="cpu"
            )
            g_res = flc.partial_dependence(
                bst_other, [0], X=X, grid_values=grid_1d, method="brute", raw_score=False, device="cuda"
            )
            np.testing.assert_allclose(g_res["average"], c_res["average"], rtol=1e-10, atol=1e-10)
