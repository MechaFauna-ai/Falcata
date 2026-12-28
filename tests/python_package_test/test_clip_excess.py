# coding: utf-8
"""``ModelSpec(target_transform="clip_excess")``: the sum of a model of the clipped target and one of the excess."""

import ctypes
import os
import pickle

import numpy as np
import pytest

import falcata as flc
from falcata import DiverseEnsemble, ModelSpec
from falcata.basic import _has_metal_predictor

HAS_CUDA = os.environ.get("TASK", "") == "cuda"
DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")),
    pytest.param("metal", marks=pytest.mark.skipif(not _has_metal_predictor(), reason="needs Metal")),
]
TREE = {"num_leaves": 15, "learning_rate": 0.1, "min_data_in_leaf": 10}
NFOLD = 3


def _data(n=900, seed=0, n_features=6):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features)).astype(np.float32)
    X[rng.random(X.shape) < 0.1] = np.nan
    Z = np.nan_to_num(X)
    y = np.sign(Z[:, 0] * Z[:, 1] + 0.5 * rng.normal(size=n))
    tail = rng.random(n) < 0.15
    y[tail] = (4.0 * np.sign(Z[:, 2] + Z[:, 3] + 0.5 * rng.normal(size=n)) + rng.normal(size=n))[tail]
    y[rng.random(n) < 0.4] = 0.0
    return X, y.astype(np.float32)


def _spec(threshold=1.0, params=None, name="pair", **kwargs):
    return ModelSpec(
        name,
        dict(TREE) if params is None else params,
        target_transform="clip_excess",
        target_transform_params={"threshold": threshold},
        **kwargs,
    )


def _fit(specs, X, y, device="cpu", **kwargs):
    base = {"num_threads": 2}
    if device == "cuda":
        base["cuda_plan"] = "auto,nonquant_deterministic:on"
    base.update(kwargs.pop("base", {}))
    args = {
        "nfold": NFOLD,
        "num_boost_round": 25,
        "early_stopping_rounds": 0,
        "include_oblique": False,
        "feature_interactions": False,
        "groupby_aggs": False,
        "missing_summary": False,
        "row_stats": False,
        "freq_encoding": False,
        "seed": 3,
    }
    args.update(kwargs)
    fold_ids = args.pop("fold_ids", None)
    ens = DiverseEnsemble(task="regression", specs=specs, base_params=base, device_type=device, **args)
    return ens.fit(X, y, fold_ids=fold_ids)


def _parts(y, threshold):
    clipped = np.clip(y, -np.float32(threshold), np.float32(threshold))
    return clipped, y - clipped


def _train(X, y, rows, params, device, seed, rounds=25):
    p = {"objective": "regression", "verbose": -1, "num_threads": 2, "device_type": device, **params}
    p.update(dict.fromkeys(("bagging_seed", "feature_fraction_seed", "extra_seed"), seed))
    if device == "cuda":
        p["cuda_plan"] = "auto,nonquant_deterministic:on"
    ds = flc.Dataset(X, label=y, params={"verbose": -1}).construct().subset(np.flatnonzero(rows))
    return flc.train(p, ds, num_boost_round=rounds)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("params", [TREE, {**TREE, "feature_fraction": 0.7}], ids=["plain", "sampled"])
def test_matches_two_manual_fits(device, params):
    X, y = _data()
    fids = (np.arange(len(y)) % NFOLD).astype(np.uint8)
    ens = _fit([_spec(params=dict(params))], X, y, device, fold_ids=fids, n_repeats=1)
    clipped, excess = _parts(y, 1.0)
    np.testing.assert_array_equal(clipped + excess, y)
    oof = np.empty(len(y))
    for f in range(NFOLD):
        tr, va = fids != f, fids == f
        manual = sum(_train(X, part, tr, params, device, seed=3 + f).predict(X) for part in (clipped, excess))
        np.testing.assert_allclose(ens.family_boosters_[0][f].predict(X), manual, rtol=1e-5, atol=1e-5)
        oof[va] = manual[va]
    np.testing.assert_allclose(ens.oof_raw_[:, 0], oof, rtol=1e-5, atol=1e-5)
    stats = ens.family_stats_[0]
    assert stats["trees_trained"] == stats["effective_trees"] == 2 * NFOLD * 25
    assert stats["target_calibration"] == [(1.0, 0.0)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("boosting", ["gbdt", "dart", "rf"])
def test_equals_the_sum_of_two_ensembles(device, boosting):
    """Early stopping, repeats and other boosting kinds: the pair is the sum of a clipped and an excess family."""
    X, y = _data(seed=1)
    params = {**TREE, "boosting": boosting, "bagging_freq": 1, "bagging_fraction": 0.7}
    args = {"early_stopping_rounds": 5, "n_repeats": 2}
    ens = _fit([_spec(params=params)], X, y, device, **args)
    parts = [_fit([ModelSpec("m", params)], X, part, device, **args) for part in _parts(y, 1.0)]
    np.testing.assert_allclose(ens.oof_raw_[:, 0], sum(p.oof_raw_[:, 0] for p in parts), rtol=1e-6, atol=1e-6)
    for k, bst in enumerate(ens.family_boosters_[0]):
        want = sum(b.predict(X, num_iteration=b.best_iteration) for b in (p.family_boosters_[0][k] for p in parts))
        np.testing.assert_allclose(bst.predict(X), want, rtol=1e-6, atol=1e-6)
        assert bst.num_trees() == sum(p.family_boosters_[0][k].num_trees() for p in parts)
    for key in ("trees_trained", "effective_trees"):
        assert ens.family_stats_[0][key] == sum(p.family_stats_[0][key] for p in parts)


@pytest.mark.parametrize("device", DEVICES)
def test_export_reload_rows_and_other_families(device, tmp_path):
    X, y = _data(seed=2)
    specs = [
        ModelSpec("raw", dict(TREE)),
        _spec(),
        _spec(2.5, name="wide"),
        ModelSpec("clip", dict(TREE), target_transform="clip", target_transform_params={"lo": -1.0, "hi": 1.0}),
    ]
    ens = _fit(specs, X, y, device)
    np.testing.assert_array_equal(ens.oof_raw_[:, 0], _fit(specs[:1], X, y, device).oof_raw_[:, 0])
    # specs share a batch only with specs of the same threshold, which must not change them
    np.testing.assert_allclose(ens.oof_raw_[:, 1], _fit([specs[0], specs[1]], X, y, device).oof_raw_[:, 1], atol=1e-6)

    ens.select("mean")
    pred = ens.predict(X)
    np.testing.assert_allclose(np.concatenate([ens.predict(X[i : i + 1]) for i in range(20)]), pred[:20], rtol=1e-6)
    np.testing.assert_allclose(pickle.loads(pickle.dumps(ens)).predict(X), pred, rtol=1e-9)
    booster = ens.to_booster()
    assert type(booster) is flc.Booster
    for name in ("model.txt", "model.falb"):
        booster.save_model(tmp_path / name)
        reloaded = flc.Booster(model_file=tmp_path / name)
        np.testing.assert_allclose(reloaded.predict(X), pred, rtol=1e-6, atol=1e-9)
        if device == "metal":
            assert reloaded._trained_on_metal()
    if device == "metal":
        # Check the clip_excess fold booster directly as well as the merged booster.
        assert all(b._trained_on_metal() for b in ens.family_boosters_[1])
        assert booster._trained_on_metal()
        np.testing.assert_allclose(booster.predict(X, device="metal"), pred, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(booster.predict(X, device="metal", deterministic=True), pred)
        # Verify via C API telemetry that Metal executed every row without CPU fallback.
        x_f32 = np.ascontiguousarray(X, dtype=np.float32)
        out_buf = np.empty(len(x_f32), dtype=np.float64)
        out_len = ctypes.c_int64(0)
        sel_backend = ctypes.c_int(0)
        cpu_rows = ctypes.c_int64(0)
        cuda_rows = ctypes.c_int64(0)
        metal_rows = ctypes.c_int64(0)
        fb_len = ctypes.c_int64(0)
        fb_buf = ctypes.create_string_buffer(256)
        rc = flc.basic._LIB.FLC_BoosterPredictForMatAutoEx(
            booster._handle,
            x_f32.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(0),  # C_API_DTYPE_FLOAT32
            ctypes.c_int64(x_f32.shape[0]),
            ctypes.c_int32(x_f32.shape[1]),
            ctypes.c_int(1),  # row-major
            ctypes.c_int(0),  # C_API_PREDICT_NORMAL
            ctypes.c_int(0),
            ctypes.c_int(-1),
            ctypes.c_char_p(b""),
            ctypes.c_int(3),  # device_mode=metal
            ctypes.c_int(1),  # deterministic=true
            None,  # cost_overrides
            ctypes.byref(sel_backend),
            ctypes.byref(cpu_rows),
            ctypes.byref(cuda_rows),
            ctypes.byref(metal_rows),
            ctypes.c_size_t(256),
            ctypes.byref(fb_len),
            fb_buf,
            None,  # out_diagnostics
            ctypes.byref(out_len),
            out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        assert rc == 0
        assert sel_backend.value == 3
        assert metal_rows.value == len(x_f32)
        assert cpu_rows.value == 0
        np.testing.assert_array_equal(out_buf, pred)
    contrib = booster.predict(X[:50], pred_contrib=True)
    np.testing.assert_allclose(contrib.sum(axis=1), pred[:50], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.ravel(ens.compress("auto").predict(X)), pred, atol=0.05)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("params", [TREE, {**TREE, "boost_from_average": False}], ids=["mean_start", "zero_start"])
def test_no_excess_and_constant_targets(device, params):
    X, y = _data(seed=3)
    base = [ModelSpec("raw", dict(params)), _spec(100.0, params=dict(params))]
    ens = _fit(base, X, y, device)
    np.testing.assert_allclose(ens.oof_raw_[:, 1], ens.oof_raw_[:, 0], rtol=1e-6, atol=1e-6)
    for constant in (0.0, 0.5, -7.0):
        ens = _fit([_spec(params=dict(params))], X, np.full(len(y), constant, dtype=np.float32), device)
        raw = _fit([ModelSpec("raw", dict(params))], X, np.full(len(y), constant, dtype=np.float32), device)
        np.testing.assert_allclose(ens.predict(X), raw.predict(X), atol=1e-5)
        if params.get("boost_from_average", True):
            np.testing.assert_allclose(ens.predict(X), constant, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_held_out_targets_do_not_reach_their_own_predictions(device):
    X, y = _data(seed=4)
    fids = (np.arange(len(y)) % NFOLD).astype(np.uint8)
    changed = y.copy()
    changed[fids == 1] = 50.0 - y[fids == 1]
    a = _fit([_spec()], X, y, device, fold_ids=fids, n_repeats=1).oof_raw_[:, 0]
    b = _fit([_spec()], X, changed, device, fold_ids=fids, n_repeats=1).oof_raw_[:, 0]
    np.testing.assert_array_equal(a[fids == 1], b[fids == 1])
    assert not np.array_equal(a[fids == 0], b[fids == 0])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("selector", ["pearson_best", "pearson_top_k", "pearson_blend"])
def test_pearson_selectors(device, selector):
    X, y = _data(seed=5)
    ens = _fit([ModelSpec("raw", dict(TREE)), _spec()], X, y, device, selector=selector)
    w = ens.selection_.weights
    fold_mean = [np.mean([b.predict(X) for b in fb], axis=0) for fb in ens.family_boosters_]
    np.testing.assert_allclose(
        ens.predict(X), w[0] * fold_mean[0] + w[1] * fold_mean[1] + ens.selection_.intercept, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(pickle.loads(pickle.dumps(ens)).predict(X), ens.predict(X), rtol=1e-9)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("metal", marks=pytest.mark.skipif(not _has_metal_predictor(), reason="needs Metal")),
    ],
)
def test_next_to_a_poisson_family(device):
    X, y = _data(seed=6)
    y = np.abs(y)
    ens = _fit([ModelSpec("poisson", {**TREE, "objective": "poisson"}), _spec()], X, y, device, selector="mean")
    # a Poisson booster predicts on the target scale; its folds are averaged as margins
    margins = np.mean([b.predict(X, raw_score=True) for b in ens.family_boosters_[0]], axis=0)
    pair = np.mean([b.predict(X) for b in ens.family_boosters_[1]], axis=0)
    w = ens.selection_.weights
    assert np.all(w > 0)
    want = w[0] * np.exp(margins) + w[1] * pair + ens.selection_.intercept
    np.testing.assert_allclose(ens.predict(X), want, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pickle.loads(pickle.dumps(ens)).predict(X), want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_early_stopping_is_not_taken_for_an_interrupted_fold(device):
    """With a time limit, folds with far fewer trees than the others are dropped; best iterations must not count."""
    X, _ = _data(n=1000, seed=8)
    fids = (np.arange(len(X)) % 5).astype(np.uint8)
    y = np.nan_to_num(X[:, 0]) + 3.0 * (np.nan_to_num(X[:, 1]) > 1.0)
    y[fids == 1] *= -1.0  # what the other folds learn makes this one worse, so its best iteration is an early one
    specs = [ModelSpec("raw", dict(TREE)), _spec()]
    args = {"nfold": 5, "fold_ids": fids, "n_repeats": 1, "early_stopping_rounds": 40, "num_boost_round": 120}
    ens = _fit(specs, X, y.astype(np.float32), device, time_limit=1000.0, **args)
    best = [b.best_iteration for b in ens.family_boosters_[-1]]
    assert min(best) < 0.25 * np.median(best)
    assert [s.name for s in ens.specs_] == ["raw", "pair"]
    assert not ens.time_limit_reached_


@pytest.mark.parametrize("device", DEVICES)
def test_constant_folds_count_their_trees(device):
    X, y = _data(n=300, seed=9)
    y = np.clip(y, -1.0, 1.0)
    y[0] = 5.0  # one row with excess: the fold that holds it out has none
    ens = _fit([_spec()], X, y, device, fold_ids=(np.arange(len(y)) % NFOLD).astype(np.uint8), n_repeats=1)
    stats = ens.family_stats_[0]
    assert stats["trees_trained"] == stats["effective_trees"] == sum(b.num_trees() for b in ens.family_boosters_[0])


@pytest.mark.parametrize("time_limit", [0.6, 1.5, 2.5])
def test_time_limit_keeps_pairs_whole(time_limit):
    X, y = _data(n=3000, seed=7)
    specs = [_spec(), _spec(name="second")]
    ens = _fit(specs, X, y, num_boost_round=3000, n_repeats=20, time_limit=time_limit, batch_mode="by_family")
    assert ens.time_limit_reached_
    for stats, folds in zip(ens.family_stats_, ens.family_boosters_, strict=True):
        assert len(folds) % NFOLD == 0
        assert len(stats["target_calibration"]) == len(folds) // NFOLD
        assert stats["trees_trained"] == sum(b.num_trees() for b in folds)
    assert np.all(np.isfinite(ens.oof_raw_))


@pytest.mark.parametrize(
    "params",
    [None, {}, {"threshold": 0.0}, {"threshold": -1.0}, {"threshold": float("inf")}, {"threshold": float("nan")},
     {"threshold": 1e-60}, {"scale": 1.0}, {"threshold": 1.0, "lo": 0.0}],
)  # fmt: skip
def test_invalid_thresholds(params):
    with pytest.raises(ValueError, match="target_transform|Target transform"):
        ModelSpec("bad", target_transform="clip_excess", target_transform_params=params)


def test_unsupported_combinations():
    X, y = _data(n=200)
    for params in ({"objective": "huber"}, {"reg_sqrt": True}, {"linear_tree": True}, {"nesterov": True}):
        with pytest.raises(ValueError, match="clip_excess"):
            _fit([_spec(params=params)], X, y)
    with pytest.raises(ValueError, match="clip_excess"):
        _fit([_spec(rows=flc.Subsample(0.5))], X, y)
    with pytest.raises(ValueError, match="requires task='regression'"):
        DiverseEnsemble(task="binary", specs=[_spec()], nfold=3).fit(X, (y > 0).astype(np.float32))
