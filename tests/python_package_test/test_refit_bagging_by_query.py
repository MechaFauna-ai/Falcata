# coding: utf-8
"""Regression tests for refitting models trained with bagging_by_query=True (#1485)."""

import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _LIB, _safe_call

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            os.environ.get("TASK", "") != "cuda",
            reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
        ),
    ),
]


def _make_ranking_data(groups, n_features=4, seed=0):
    rng = np.random.default_rng(seed)
    group = np.asarray(groups, dtype=np.int32)
    n_rows = int(group.sum())
    X = rng.normal(size=(n_rows, n_features))
    y = rng.integers(0, 4, size=n_rows)
    return X, y, group


def _base_params(device, *, objective="lambdarank", boosting="gbdt", bagging_fraction=0.7, bagging_freq=3, **extra):
    params = {
        "objective": objective,
        "boosting_type": boosting,
        "device_type": device,
        "verbosity": -1,
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "num_threads": 2,
        "bagging_fraction": bagging_fraction,
        "bagging_freq": bagging_freq,
        "bagging_by_query": True,
        "deterministic": True,
        "seed": 0,
        "bagging_seed": 17,
        **extra,
    }
    if device == "cuda":
        params["cuda_plan"] = "auto,nonquant_deterministic:on"
    return params


def _trees_only(model):
    return model.model_to_string().split("parameters:")[0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bagging_freq", [3, 1])
@pytest.mark.parametrize("objective", ["lambdarank", "rank_xendcg", "query_softmax", "yetirank"])
def test_refit_and_refit_many_match_bagging_by_query_false(device, bagging_freq, objective):
    X, y, group = _make_ranking_data(np.full(20, 20), seed=0)
    params = _base_params(device, objective=objective, bagging_fraction=0.7, bagging_freq=bagging_freq)
    model = flc.train(params, flc.Dataset(X, y, group=group, params=params), num_boost_round=5)

    before_preds = model.predict(X)
    ref_default = model.refit(X, y, group=group, decay_rate=0.5)
    ref_false = model.refit(X, y, group=group, decay_rate=0.5, dataset_params={"bagging_by_query": False})
    np.testing.assert_allclose(ref_default.predict(X), ref_false.predict(X), rtol=0, atol=1e-12)
    assert np.max(np.abs(ref_default.predict(X) - before_preds)) > 1e-6
    assert _trees_only(ref_default) == _trees_only(ref_false)

    y2 = 3 - y
    many_default = model.refit_many(X, [y, y2], group=group, decay_rate=0.5)
    many_false = model.refit_many(X, [y, y2], group=group, decay_rate=0.5, dataset_params={"bagging_by_query": False})
    for got, expected in zip(many_default, many_false, strict=True):
        np.testing.assert_allclose(got.predict(X), expected.predict(X), rtol=0, atol=1e-12)
        assert _trees_only(got) == _trees_only(expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("decay_rate", [0.0, 0.5, 0.9, 1.0])
@pytest.mark.parametrize("bagging_fraction", [0.4, 0.7, 0.95])
@pytest.mark.parametrize("bagging_freq", [1, 3])
def test_refit_varying_bagging_and_decay_rates(device, decay_rate, bagging_fraction, bagging_freq):
    X, y, group = _make_ranking_data(np.full(20, 20), seed=3)
    params = _base_params(device, bagging_fraction=bagging_fraction, bagging_freq=bagging_freq)
    model = flc.train(params, flc.Dataset(X, y, group=group, params=params), num_boost_round=5)

    ref_default = model.refit(X, y, group=group, decay_rate=decay_rate)
    ref_false = model.refit(X, y, group=group, decay_rate=decay_rate, dataset_params={"bagging_by_query": False})
    np.testing.assert_allclose(ref_default.predict(X), ref_false.predict(X), rtol=0, atol=1e-12)
    assert _trees_only(ref_default) == _trees_only(ref_false)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "refit_groups",
    [
        [1, 1, 2, 5, 11, 30, 50],
        [1, 3, 7, 19, 30, 60, 80, 100],
        np.full(35, 16, dtype=np.int32).tolist(),
    ],
)
def test_refit_different_dataset_sizes_and_query_layouts(device, refit_groups):
    X, y, group = _make_ranking_data(np.full(20, 20), seed=5)
    X_new, y_new, group_new = _make_ranking_data(refit_groups, seed=6)
    rng = np.random.default_rng(7)
    w_new = rng.uniform(0.2, 2.5, size=len(y_new))

    params = _base_params(device, bagging_fraction=0.7, bagging_freq=3)
    model = flc.train(params, flc.Dataset(X, y, group=group, params=params), num_boost_round=5)

    ref_default = model.refit(X_new, y_new, group=group_new, weight=w_new, decay_rate=0.4)
    ref_false = model.refit(
        X_new, y_new, group=group_new, weight=w_new, decay_rate=0.4, dataset_params={"bagging_by_query": False}
    )
    np.testing.assert_allclose(ref_default.predict(X_new), ref_false.predict(X_new), rtol=0, atol=1e-12)
    assert _trees_only(ref_default) == _trees_only(ref_false)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "extra",
    [
        {"boosting_type": "dart"},
        {"boosting_type": "rf", "feature_fraction": 0.8},
        {"objective": "regression"},
        {"linear_tree": True},
        {"tree_growth": "oblivious", "max_depth": 3},
        {"path_smooth": 5.0},
    ],
)
def test_refit_bagging_by_query_modes(device, extra):
    X, y, group = _make_ranking_data(np.full(20, 20), seed=9)
    if extra.get("objective") == "regression":
        y = X[:, 0] * 1.5 - X[:, 1]
    params = _base_params(device, bagging_fraction=0.7, bagging_freq=3, **extra)
    model = flc.train(params, flc.Dataset(X, y, group=group, params=params), num_boost_round=5)

    before_preds = model.predict(X)
    ref_default = model.refit(X, y, group=group, decay_rate=0.5)
    ref_false = model.refit(X, y, group=group, decay_rate=0.5, dataset_params={"bagging_by_query": False})
    np.testing.assert_allclose(ref_default.predict(X), ref_false.predict(X), rtol=0, atol=1e-12)
    assert np.max(np.abs(ref_default.predict(X) - before_preds)) > 1e-6
    assert _trees_only(ref_default) == _trees_only(ref_false)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bagging_freq", [1, 3])
@pytest.mark.parametrize("start_iters", [3, 4])
def test_in_place_noop_refit_preserves_bagging_state_for_continued_training(device, bagging_freq, start_iters):
    X, y, group = _make_ranking_data(np.full(20, 20), seed=11)
    params = _base_params(device, bagging_fraction=0.7, bagging_freq=bagging_freq)

    b1 = flc.Booster(params, flc.Dataset(X, y, group=group, params=params, free_raw_data=False))
    b2 = flc.Booster(params, flc.Dataset(X, y, group=group, params=params, free_raw_data=False))
    for _ in range(start_iters):
        b1.update()
        b2.update()

    b2.reset_parameter({"refit_decay_rate": 1.0})
    leaf_preds = np.ascontiguousarray(b2.predict(X, pred_leaf=True).astype(np.int32))
    _safe_call(
        _LIB.FLC_BoosterRefit(
            b2._handle,
            leaf_preds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(leaf_preds.shape[0]),
            ctypes.c_int32(leaf_preds.shape[1]),
        )
    )

    for _ in range(4):
        b1.update()
        b2.update()

    np.testing.assert_array_equal(b1.predict(X), b2.predict(X))
    assert _trees_only(b1) == _trees_only(b2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bagging_by_query", [False, True])
@pytest.mark.parametrize(
    "reset_params",
    [
        {"bagging_freq": 0},
        {"bagging_fraction": 1.0},
        {"bagging_freq": 1},
    ],
)
def test_in_place_refit_after_subset_bagging_reset(device, bagging_by_query, reset_params):
    X, y, group = _make_ranking_data(np.full(20, 20), seed=23)
    params = _base_params(device, bagging_fraction=0.7, bagging_freq=3, bagging_by_query=bagging_by_query)
    ds = flc.Dataset(X, y, group=group, params=params, free_raw_data=False)
    booster = flc.Booster(params, ds)
    for _ in range(4):
        booster.update()

    booster.reset_parameter({**reset_params, "refit_decay_rate": 0.5})
    before = booster.predict(X)
    leaf_preds = np.ascontiguousarray(booster.predict(X, pred_leaf=True).astype(np.int32))
    _safe_call(
        _LIB.FLC_BoosterRefit(
            booster._handle,
            leaf_preds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(leaf_preds.shape[0]),
            ctypes.c_int32(leaf_preds.shape[1]),
        )
    )
    after = booster.predict(X)
    assert np.all(np.isfinite(after))
    assert np.max(np.abs(after - before)) > 1e-6

    for _ in range(2):
        booster.update()
    assert np.all(np.isfinite(booster.predict(X)))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bagging_by_query", [False, True])
def test_in_place_linear_tree_subset_refit_with_nans(device, bagging_by_query):
    X, y, group = _make_ranking_data(np.full(20, 20), seed=29)
    X[280::13, 1] = np.nan
    params = _base_params(
        device, bagging_fraction=0.7, bagging_freq=3, bagging_by_query=bagging_by_query, linear_tree=True
    )
    ds = flc.Dataset(X, y, group=group, params=params, free_raw_data=False)
    booster = flc.Booster(params, ds)
    for _ in range(4):
        booster.update()

    booster.reset_parameter({"refit_decay_rate": 0.5})
    leaf_preds = np.ascontiguousarray(booster.predict(X, pred_leaf=True).astype(np.int32))
    _safe_call(
        _LIB.FLC_BoosterRefit(
            booster._handle,
            leaf_preds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(leaf_preds.shape[0]),
            ctypes.c_int32(leaf_preds.shape[1]),
        )
    )
    assert np.all(np.isfinite(booster.predict(X)))
    for _ in range(2):
        booster.update()
    assert np.all(np.isfinite(booster.predict(X)))


@pytest.mark.parametrize("device", DEVICES)
def test_refit_merged_ensemble_with_bagging_by_query(device):
    X, y, group = _make_ranking_data(np.full(20, 20), seed=31)
    X_new, y_new, group_new = _make_ranking_data([1, 4, 15, 30, 50, 100], seed=32)
    p1 = _base_params(device, bagging_fraction=0.7, bagging_freq=3, seed=1)
    p2 = _base_params(device, bagging_fraction=0.7, bagging_freq=3, seed=2)
    m1 = flc.train(p1, flc.Dataset(X, y, group=group, params=p1), num_boost_round=4)
    m2 = flc.train(p2, flc.Dataset(X, y, group=group, params=p2), num_boost_round=4)
    merged = flc.merge_boosters([m1, m2], weights=[0.4, 0.6], intercept=0.1)

    before = merged.predict(X_new)
    ref_true = merged.refit(X_new, y_new, group=group_new, decay_rate=0.5, dataset_params=p1)
    ref_false = merged.refit(
        X_new,
        y_new,
        group=group_new,
        decay_rate=0.5,
        dataset_params={**p1, "bagging_by_query": False},
    )
    np.testing.assert_allclose(ref_true.predict(X_new), ref_false.predict(X_new), rtol=0, atol=1e-12)
    assert np.max(np.abs(ref_true.predict(X_new) - before)) > 1e-6
    assert _trees_only(ref_true) == _trees_only(ref_false)


@pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)
@pytest.mark.parametrize("objective", ["lambdarank", "rank_xendcg"])
def test_cpu_vs_cuda_refit_bagging_by_query_parity(objective):
    X, y, group = _make_ranking_data(np.full(20, 20), seed=13)
    X_new, y_new, group_new = _make_ranking_data([1, 2, 7, 15, 25, 50, 100, 100], seed=14)
    params = _base_params("cpu", objective=objective, bagging_fraction=0.7, bagging_freq=3)
    model = flc.train(params, flc.Dataset(X, y, group=group, params=params), num_boost_round=5)

    ref_cpu = model.refit(X_new, y_new, group=group_new, decay_rate=0.5)
    ref_cuda = model.refit(
        X_new,
        y_new,
        group=group_new,
        decay_rate=0.5,
        dataset_params={"device_type": "cuda", "cuda_plan": "auto,nonquant_deterministic:on"},
    )
    np.testing.assert_allclose(ref_cpu.predict(X_new), ref_cuda.predict(X_new), rtol=1e-5, atol=1e-6)


def _find_cli_binary():
    lib_path = Path(flc.libpath._LIB_PATH).resolve()
    for candidate in (lib_path.parent / "falcata", Path(__file__).resolve().parents[2] / "falcata"):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bagging_freq", [3, 1])
def test_cli_refit_bagging_by_query(tmp_path, device, bagging_freq):
    cli = _find_cli_binary()
    if cli is None:
        pytest.skip("falcata CLI binary not built alongside lib_falcata")

    X, y, group = _make_ranking_data(np.full(20, 20), seed=19)
    data_path = tmp_path / "rank.tsv"
    query_path = tmp_path / "rank.tsv.query"
    with data_path.open("w", encoding="utf-8") as f:
        for i in range(len(y)):
            f.write("\t".join([str(int(y[i]))] + [f"{v:.6f}" for v in X[i]]) + "\n")
    with query_path.open("w", encoding="utf-8") as f:
        for g in group:
            f.write(f"{int(g)}\n")

    model_path = tmp_path / f"model_{device}_{bagging_freq}.txt"
    out_true = tmp_path / f"refit_true_{device}_{bagging_freq}.txt"
    out_false = tmp_path / f"refit_false_{device}_{bagging_freq}.txt"
    extra_cuda = ["cuda_plan=auto,nonquant_deterministic:on"] if device == "cuda" else []
    common = [
        f"device_type={device}",
        "objective=lambdarank",
        "num_leaves=7",
        "min_data_in_leaf=5",
        "num_threads=2",
        "bagging_fraction=0.7",
        f"bagging_freq={bagging_freq}",
        "deterministic=true",
        "seed=0",
        "verbosity=-1",
        *extra_cuda,
    ]
    subprocess.run(
        [
            str(cli),
            "task=train",
            f"data={data_path}",
            f"output_model={model_path}",
            "num_iterations=5",
            "bagging_by_query=true",
            *common,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            str(cli),
            "task=refit",
            f"data={data_path}",
            f"input_model={model_path}",
            f"output_model={out_true}",
            f"output_result={tmp_path / f'leaf_t_{device}_{bagging_freq}.txt'}",
            "bagging_by_query=true",
            "refit_decay_rate=0.5",
            *common,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            str(cli),
            "task=refit",
            f"data={data_path}",
            f"input_model={model_path}",
            f"output_model={out_false}",
            f"output_result={tmp_path / f'leaf_f_{device}_{bagging_freq}.txt'}",
            "bagging_by_query=false",
            "refit_decay_rate=0.5",
            *common,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (
        out_true.read_text(encoding="utf-8").split("parameters:")[0]
        == out_false.read_text(encoding="utf-8").split("parameters:")[0]
    )
