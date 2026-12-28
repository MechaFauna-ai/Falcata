"""``Booster.refit_many``: the models of one ``refit`` call per target, with one binning and one tree traversal."""

import subprocess
import sys
from os import environ, getenv
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import scipy.sparse

import falcata as flc
from falcata.basic import _LIB, FalcataError, _InnerPredictor

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(getenv("TASK", "") != "cuda", reason="needs a CUDA build")),
]


def _params(device, **extra):
    params = {
        "objective": "regression",
        "device_type": device,
        "verbose": -1,
        "num_threads": 4,
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        **extra,
    }
    if device == "cuda":
        # default CUDA float sums depend on the order of atomics: two runs of the same refit differ in the last bits
        params["cuda_plan"] = "auto,nonquant_deterministic:on"
    return params


def _data(n=3000, seed=0, nan=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] * X[:, 2] + rng.normal(size=n)).astype(np.float32)
    if nan:
        X[rng.random(X.shape) < 0.15] = np.nan
    return X, y


def _targets(y):
    return [np.clip(y, -1, 1), y, 3 * y + 2, np.sign(y) * np.sqrt(np.abs(y))]


def _assert_same_model(got, expected, device):
    """Same trees, same leaf values."""
    a, b = got.trees_to_dataframe(), expected.trees_to_dataframe()
    pd.testing.assert_frame_equal(a.drop(columns="value"), b.drop(columns="value"))
    if device == "cpu":
        np.testing.assert_array_equal(a["value"], b["value"])
    else:
        np.testing.assert_allclose(a["value"], b["value"], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("decay_rate", [0.0, 0.9])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("nan", [False, True])
@pytest.mark.parametrize("reloaded", [False, True])
def test_matches_separate_refits(device, decay_rate, weighted, nan, reloaded):
    X, y = _data(nan=nan)
    X_new, y_new = _data(seed=1, nan=nan)
    weight = np.random.default_rng(2).uniform(0.1, 3, len(y_new)) if weighted else None
    params = _params(device)
    model = flc.train(params, flc.Dataset(X, y, params=params), 12)
    if reloaded:
        model = flc.Booster(model_str=model.model_to_string())
    before, before_text = model.predict(X_new), model.model_to_string()

    refitted = model.refit_many(X_new, _targets(y_new), decay_rate=decay_rate, weight=weight)

    assert len(refitted) == 4
    for target, got in zip(_targets(y_new), refitted, strict=True):
        expected = model.refit(X_new, target, decay_rate=decay_rate, weight=weight)
        _assert_same_model(got, expected, device)
        np.testing.assert_allclose(got.predict(X_new), expected.predict(X_new), rtol=0 if device == "cpu" else 1e-9)
        if device == "cpu":
            assert got.model_to_string() == expected.model_to_string()
    np.testing.assert_array_equal(model.predict(X_new), before)
    assert model.model_to_string() == before_text


@pytest.mark.parametrize("device", DEVICES)
def test_cuda_and_cpu_refits_agree(device):
    X, y = _data()
    model = flc.train(_params("cpu"), flc.Dataset(X, y), 10)
    cpu = model.refit_many(X, _targets(y), decay_rate=0.5)
    other = model.refit_many(X, _targets(y), decay_rate=0.5, dataset_params=_params(device))
    for a, b in zip(cpu, other, strict=True):
        np.testing.assert_allclose(a.predict(X), b.predict(X), rtol=1e-4, atol=1e-5)


def test_dense_data_is_traversed_once_in_the_core():
    X, y = _data()
    model = flc.train(_params("cpu"), flc.Dataset(X, y), 5)
    native = _LIB.FLC_BoosterRefitManyForMat
    with (
        patch.object(_InnerPredictor, "predict", side_effect=AssertionError("traversal in Python")),
        patch.object(_LIB, "FLC_BoosterRefitManyForMat", side_effect=native) as refit,
    ):
        model.refit_many(X, _targets(y))
    assert refit.call_count == 1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["csr", "csc", "coo", "pandas", "fortran", "int", "list"])
def test_input_formats(kind, device):
    X, y = _data()
    X = np.round(np.where(np.abs(X) < 0.5, 0, X) * 4)
    data = {
        "csr": scipy.sparse.csr_matrix,
        "csc": scipy.sparse.csc_matrix,
        "coo": scipy.sparse.coo_matrix,
        "pandas": pd.DataFrame,
        "fortran": np.asfortranarray,
        "int": lambda a: a.astype(np.int64),
        "list": lambda a: a.tolist(),
    }[kind](X)
    if kind == "list":
        data = [np.asarray(X[:1000]), np.asarray(X[1000:])]
    params = _params(device)
    model = flc.train(params, flc.Dataset(X, y, params=params), 5)
    if kind == "list":  # as refit: a list of matrices is Dataset data, but not prediction data
        with pytest.raises(ValueError, match="Cannot convert data list|must be 2 dimensional"):
            model.refit_many(data, _targets(y))
        return
    real, calls = _InnerPredictor.predict, []

    def count(self, *args, **kwargs):
        calls.append(kwargs.get("pred_leaf"))
        return real(self, *args, **kwargs)

    with patch.object(_InnerPredictor, "predict", count):
        refitted = model.refit_many(data, _targets(y))
    # on CUDA no format is traversed by the CPU predictor
    assert calls == ([] if kind in ("fortran", "int") or device == "cuda" else [True])
    for target, got in zip(_targets(y), refitted, strict=True):
        _assert_same_model(got, model.refit(data, target), device)


def test_target_containers():
    X, y = _data()
    model = flc.train(_params("cpu"), flc.Dataset(X, y), 3)
    expected = [b.predict(X) for b in model.refit_many(X, _targets(y))]
    matrix = np.column_stack(_targets(y))
    containers = [matrix, pd.DataFrame(matrix), [t.tolist() for t in _targets(y)], tuple(map(pd.Series, _targets(y)))]
    containers.append([pd.DataFrame(t) for t in _targets(y)])
    try:
        import pyarrow as pa  # noqa: PLC0415

        containers.append([pa.chunked_array([t[:100], t[100:]]) for t in _targets(y)])
        flags = [pa.array(t > 0) for t in _targets(y)]
        nulls = [pa.array(np.where(t > 0, t, 0), mask=t < 0, type=pa.float32()) for t in _targets(y)]

        class Stream:  # an exporter that has the Arrow protocol only
            def __init__(self, array):
                self.array = pa.chunked_array([array])

            def __len__(self):
                return len(self.array)

            def __arrow_c_stream__(self, requested_schema=None):
                return self.array.__arrow_c_stream__(requested_schema)

        class Array:  # the same for one array
            def __init__(self, array):
                self.array = array

            def __len__(self):
                return len(self.array)

            def __arrow_c_array__(self, requested_schema=None):
                return self.array.__arrow_c_array__(requested_schema)

        for arrow in (flags, [Stream(t) for t in flags], [Array(t) for t in flags]):
            for a, b in zip(model.refit_many(X, arrow), [model.refit(X, t) for t in arrow], strict=True):
                np.testing.assert_array_equal(a.predict(X), b.predict(X))
        for arrow in (nulls, [Stream(t) for t in nulls], [Array(t) for t in nulls]):
            with pytest.raises(flc.basic.FalcataError, match="Label contains NaN"):
                model.refit_many(X, arrow)
            with pytest.raises(flc.basic.FalcataError, match="Label contains NaN"):
                model.refit(X, arrow[0])
    except ImportError:
        pass
    for targets in containers:
        got = [b.predict(X) for b in model.refit_many(X, targets)]
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "extra",
    [
        {"objective": "binary"},
        {"objective": "multiclass", "num_class": 3},
        {"objective": "poisson"},
        {"objective": "regression_l1"},
        {"linear_tree": True},
        {"path_smooth": 5.0, "lambda_l1": 1.0},
        {"boosting": "rf", "bagging_freq": 1, "bagging_fraction": 0.7},
    ],
    ids=lambda e: "-".join(map(str, e.values())),
)
def test_other_objectives_and_boosting_types(device, extra):
    X, y = _data()
    params = _params(device, **extra)
    objective = params["objective"]
    if objective in ("binary", "multiclass"):
        targets = [np.digitize(y, edges) for edges in (([0], [1]) if objective == "binary" else ([-1, 1], [0, 0.5]))]
    elif objective == "poisson":
        targets = [np.abs(y), np.floor(np.abs(y))]
    else:
        targets = _targets(y)[:2]
    model = flc.train(params, flc.Dataset(X, targets[0], params=params), 5)
    for target, got in zip(targets, model.refit_many(X, targets, decay_rate=0.3), strict=True):
        expected = model.refit(X, target, decay_rate=0.3)
        np.testing.assert_allclose(got.predict(X), expected.predict(X), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reloaded", [False, True])
@pytest.mark.parametrize(
    "dataset_params", [None, {"bagging_freq": 0}, {"bagging_freq": 0, "data_sample_strategy": "goss"}]
)
@pytest.mark.parametrize("objective", ["regression", "binary"])
def test_source_stopped_on_out_of_bag_rows(objective, dataset_params, reloaded, device):
    X, y = _data()
    X_new, y_new = _data(seed=1)
    targets = _targets(y_new)
    if objective == "binary":
        y, targets = (y > 0).astype(np.float32), [(t > 0.5).astype(np.float32) for t in targets]
    params = _params(
        device,
        objective=objective,
        bagging_freq=1,
        bagging_fraction=0.7,
        learning_rate=0.3,
        oob_early_stopping_window=5,
    )
    model = flc.train(params, flc.Dataset(X, y), 300)
    assert 0 < model.oob_stop_iterations()[0] == model.current_iteration() < 300
    if reloaded:
        model = flc.Booster(model_str=model.model_to_string())

    refitted = model.refit_many(X_new, targets, dataset_params=dataset_params)

    for target, got in zip(targets, refitted, strict=True):
        expected = model.refit(X_new, target, dataset_params=dataset_params)
        _assert_same_model(got, expected, device)
        for booster in (got, expected):
            assert booster.num_trees() == model.num_trees()
            assert len(booster.oob_stop_iterations()) == 0  # refit grows no trees that could stop
            assert "oob_early_stopping_window" not in booster.params
            assert "oob_early_stopping_window" not in booster.model_to_string()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("window", [0, 5])
def test_native_refits_with_an_out_of_bag_window_agree(window, device):
    import ctypes  # noqa: PLC0415

    X, y = _data(800)
    target = (y * 2).astype(np.float32)
    model = flc.train(_params(device), flc.Dataset(X, y), 8)
    leaves = model.predict(X, pred_leaf=True).astype(np.int32)
    ptr_leaves = leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    shape = ctypes.c_int32(leaves.shape[0]), ctypes.c_int32(leaves.shape[1])
    dataset = flc.Dataset(X, target).construct()
    params = _params(device, bagging_freq=1, bagging_fraction=0.7, oob_early_stopping_window=window)
    text = " ".join(f"{key}={value}" for key, value in params.items()).encode()
    one = ctypes.c_void_p()
    assert _LIB.FLC_BoosterCreate(dataset._handle, text, ctypes.byref(one)) == 0
    one_booster = flc.Booster._from_handle(one)
    assert _LIB.FLC_BoosterMerge(one, model._handle) == 0
    assert _LIB.FLC_BoosterRefit(one, ptr_leaves, *shape) == 0
    many = (ctypes.c_void_p * 1)()
    ptr_target = target.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    status = _LIB.FLC_BoosterRefitMany(
        model._handle, ptr_leaves, *shape, dataset._handle, text, ptr_target, ctypes.c_int32(1), many
    )
    assert status == 0
    many_booster = flc.Booster._from_handle(ctypes.c_void_p(many[0]))
    _assert_same_model(many_booster, one_booster, device)
    # both keep the parameters they were given; no target has stopped
    expected = [0] if window else []
    assert many_booster.oob_stop_iterations().tolist() == one_booster.oob_stop_iterations().tolist() == expected
    kept = f"[oob_early_stopping_window: {window}]"
    assert (kept in many_booster.model_to_string()) == (kept in one_booster.model_to_string()) == (window > 0)


def test_results_are_independent_boosters():
    X, y = _data()
    model = flc.train(_params("cpu"), flc.Dataset(X, y), 4)
    first, second = model.refit_many(X, _targets(y)[:2])
    before = second.predict(X)
    first.set_leaf_output(0, 0, 100.0)
    np.testing.assert_array_equal(second.predict(X), before)
    del first, model
    np.testing.assert_array_equal(second.predict(X), before)
    assert flc.train(_params("cpu"), flc.Dataset(X, y), 2, init_model=second).current_iteration() == 6


def test_the_native_call_restores_the_label():
    import ctypes  # noqa: PLC0415

    X, y = _data(500)
    model = flc.train(_params("cpu"), flc.Dataset(X, y), 2)
    dataset = flc.Dataset(X, y).construct()
    leaves = model.predict(X, pred_leaf=True).astype(np.int32)
    targets = np.stack([y * 2, y * 3])

    def call(nrow, num_targets):
        handles = (ctypes.c_void_p * 2)()
        status = _LIB.FLC_BoosterRefitMany(
            model._handle,
            leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(nrow),
            ctypes.c_int32(leaves.shape[1]),
            dataset._handle,
            b"objective=regression verbose=-1 refit_decay_rate=0.5",
            targets.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int32(num_targets),
            handles,
        )
        for handle in handles:
            if handle:
                _LIB.FLC_BoosterFree(ctypes.c_void_p(handle))
        return status, [bool(handle) for handle in handles]

    assert call(500, 2) == (0, [True, True])
    np.testing.assert_array_equal(dataset.get_field("label"), y)
    assert call(499, 2) == (-1, [False, False])
    assert call(500, 0) == (-1, [False, False])
    leaves[-1, -1] = 1000  # refused before any tree changes, and the label is restored
    assert call(500, 2) == (-1, [False, False])
    np.testing.assert_array_equal(dataset.get_field("label"), y)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("multi_target", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_refitting_on_the_training_dataset_leaves_the_source_unchanged(fail, multi_target, device):
    # the label is replaced on the Dataset the source trains on: its pending gradients must survive
    import ctypes  # noqa: PLC0415

    X, y = _data(800)
    params = _params(device, trees_per_gradient=3, feature_fraction=0.5)
    model = flc.train(_params(device), flc.Dataset(X, y), 3)
    leaves = model.predict(X, pred_leaf=True).astype(np.int32)
    if fail:
        leaves[0, 0] = -1
    if multi_target:
        params.update(objective="multi_regression", num_class=2)
    label = np.column_stack([y, -y]) if multi_target else y

    def train(refit):
        dataset = flc.Dataset(X, label, params=params)
        booster = flc.Booster(params, dataset)
        for i in range(8):
            if refit and i == 4:
                handles = (ctypes.c_void_p * 1)()
                status = _LIB.FLC_BoosterRefitMany(
                    model._handle,
                    leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.c_int32(len(X)),
                    ctypes.c_int32(leaves.shape[1]),
                    dataset._handle,
                    f"objective=regression verbose=-1 device_type={device}".encode(),
                    (y * 2).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_int32(1),
                    handles,
                )
                assert status == (-1 if fail else 0)
                if handles[0]:
                    _LIB.FLC_BoosterFree(ctypes.c_void_p(handles[0]))
            booster.update()
        return booster.model_to_string()

    assert train(refit=True) == train(refit=False)


def test_validation():
    X, y = _data(500)
    model = flc.train(_params("cpu"), flc.Dataset(X, y), 2)
    with pytest.raises(ValueError, match="at least one"):
        model.refit_many(X, [])
    with pytest.raises(ValueError, match="same length"):
        model.refit_many(X, [y, y[:-1]])
    with pytest.raises((ValueError, FalcataError)):
        model.refit_many(X, [y[:-1], y[:-1]])
    with pytest.raises(ValueError, match="1 dimensions"):
        model.refit_many(X, y)
    with pytest.raises(FalcataError, match="has 5 features, but the model was trained on 6"):
        model.refit_many(X[:, :-1], [y])
    for network in ({"machines": "localhost:12400"}, {"workers": "localhost:12400"}, {"num_machines": 2}):
        with pytest.raises(FalcataError, match="distributed"):
            model.refit_many(X, [y], dataset_params=network)
    frame = pd.DataFrame(X, columns=list("abcdef"))
    named = flc.train(_params("cpu"), flc.Dataset(frame, y), 2)
    with pytest.raises(FalcataError, match="at position 0"):
        named.refit_many(frame.rename(columns={"a": "z"}), [y], validate_features=True)
    multi = flc.train(_params("cpu", objective="multi_regression", num_class=2), flc.Dataset(X, np.c_[y, -y]), 2)
    with pytest.raises(FalcataError, match="label"):
        multi.refit_many(X, [y])
    vector = flc.train(
        _params("cpu", objective="multi_regression", num_class=2, tree_mode="vector_leaf"),
        flc.Dataset(X, np.column_stack([y, -y])),
        2,
    )
    with pytest.raises(FalcataError, match="vector-leaf"):
        vector.refit_many(X, [y])


@pytest.mark.skipif(getenv("TASK", "") != "cuda", reason="needs a CUDA build")
def test_the_wide_cuda_learner_is_refused():
    X, y = _data(500)
    params = _params("cuda", split_select_weights=[1.0] * 6)
    model = flc.train(params, flc.Dataset(X, y, params=params), 2)
    with pytest.raises(FalcataError, match="does not support refitting"):
        model.refit_many(X, [y])
    with pytest.raises(FalcataError, match="does not support refitting"):
        model.refit(X, y)


@pytest.mark.skipif(getenv("TASK", "") != "cuda", reason="needs a CUDA build")
@pytest.mark.parametrize(
    ("switches", "path"),
    [
        ("predict_chunk_rows=64", "kept on the device"),
        ("vramfree=0", "read from the host"),
        ("predict_chunk_rows=64,vramfree=0", "read from the host"),
    ],
)
def test_leaves_in_chunks_and_without_device_memory(switches, path):
    # a new process: FALCATA_DEBUG is read once
    code = """
import sys
sys.path.insert(0, sys.argv[1])
import scipy.sparse
import test_refit_many as t
X, y = t._data(1000, nan=True)
params = t._params("cuda", verbose=2)
model = t.flc.train(params, t.flc.Dataset(X, y, params=params), 6)
for data in (X, scipy.sparse.csr_matrix(X)):
    refitted = model.refit_many(data, t._targets(y))
    for target, got in zip(t._targets(y), refitted, strict=True):
        t._assert_same_model(got, model.refit(data, target), "cuda")
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(Path(__file__).parent)],
        env={**environ, "FALCATA_DEBUG": switches},
        capture_output=True,
        text=True,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-4000:]
    lines = [line for line in output.splitlines() if "Refit leaves (" in line]
    assert len(lines) == 2  # one decision per call
    assert all(path in line for line in lines), lines


def check_random_case(seed, device):
    """Compare refit_many with separate refits on one random problem."""
    rng = np.random.default_rng(seed)
    n, f, k = int(rng.integers(50, 1500)), int(rng.integers(1, 10)), int(rng.integers(1, 6))
    X = rng.normal(size=(n, f)).astype(rng.choice([np.float32, np.float64]))
    categorical = f > 1 and rng.random() < 0.3
    if categorical:
        X[:, 0] = rng.integers(0, 15, n)
    if rng.random() < 0.4:
        X[rng.random((n, f)) < 0.2] = np.nan
    data = X
    layout = rng.integers(0, 4)
    if layout == 1:
        data = np.asfortranarray(X)
    elif layout == 2:
        data = scipy.sparse.csr_matrix(np.where(rng.random((n, f)) < 0.5, 0, X))
    elif layout == 3:
        data = pd.DataFrame(X)
    objective = str(rng.choice(["regression", "binary", "multiclass", "huber", "poisson"]))
    num_class = 3 if objective == "multiclass" else 1
    if objective in ("regression", "huber"):
        targets = [rng.normal(size=n) * 10.0 ** rng.integers(-2, 3) + rng.normal() for _ in range(k)]
    elif objective == "poisson":
        targets = [rng.poisson(rng.uniform(0.5, 5), n) for _ in range(k)]
    else:
        targets = [rng.integers(0, max(2, num_class), n) for _ in range(k)]
    params = _params(
        device,
        objective=objective,
        num_class=num_class,
        num_leaves=int(rng.integers(2, 40)),
        min_data_in_leaf=int(rng.integers(1, 20)),
        lambda_l1=float(rng.choice([0, 0.5])),
        lambda_l2=float(rng.choice([0, 1])),
        path_smooth=float(rng.choice([0, 2])),
        boost_from_average=bool(rng.random() < 0.7),
        seed=seed,
    )
    kwargs = {
        "decay_rate": float(rng.choice([0, 0.5, 0.9])),
        "weight": rng.uniform(0.1, 3, n) if rng.random() < 0.5 else None,
        "init_score": rng.normal(size=n) if num_class == 1 and rng.random() < 0.3 else None,
        "categorical_feature": [0] if categorical else "auto",
    }
    dataset = flc.Dataset(data, targets[0], params=params, categorical_feature=kwargs["categorical_feature"])
    model = flc.train(params, dataset, int(rng.integers(1, 8)))
    if rng.random() < 0.4:
        model = flc.Booster(model_str=model.model_to_string())
    text = model.model_to_string()
    for target, got in zip(targets, model.refit_many(data, targets, **kwargs), strict=True):
        _assert_same_model(got, model.refit(data, target, **kwargs), device)
    assert model.model_to_string() == text


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(12))
def test_random_problems_match_separate_refits(seed, device):
    check_random_case(seed, device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["multiclass", "multiclassova"])
@pytest.mark.parametrize("linear_tree", [False, True])
def test_refit_to_a_class_without_trees(device, objective, linear_tree):
    """A class absent in training has only constant trees; a refit where it is present must learn its share."""
    X, y = _data(n=1500)
    label = (y > 0).astype(np.float32)
    new_label = label.copy()
    new_label[:300] = 2
    params = _params(device, objective=objective, num_class=3, linear_tree=linear_tree)
    model = flc.train(params, flc.Dataset(X, label, params=params), 30)
    separate = model.refit(X, new_label, decay_rate=0.0)
    for refitted in (separate, model.refit_many(X, [label, new_label], decay_rate=0.0)[1]):
        assert refitted.predict(X)[:, -1].mean() == pytest.approx(0.2, abs=0.02)
