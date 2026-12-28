# coding: utf-8
"""Calibrated asinh and clip target transforms of ``ModelSpec`` (robust regression candidates)."""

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
TRANSFORMS = {"asinh": {"scale": 0.5}, "clip": {"lo": -1.0, "hi": 1.0}}


def _signed_zero_inflated(n=900, seed=0, n_features=6):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features)).astype(np.float32)
    X[rng.random(X.shape) < 0.1] = np.nan
    signal = np.nan_to_num(X[:, 0]) - 0.7 * np.nan_to_num(X[:, 1])
    y = signal + rng.standard_t(2.0, size=n)
    y[rng.random(n) < 0.4] = 0.0
    return X, y.astype(np.float32)


def _apply(name, y):
    y64 = np.asarray(y, dtype=np.float64)
    return np.arcsinh(y64 / 0.5) if name == "asinh" else np.clip(y64, -1.0, 1.0)


def _fit(specs, X, y, device="cpu", **kwargs):
    base = {"num_threads": 2}
    if device == "cuda":
        base["cuda_plan"] = "auto,nonquant_deterministic:on"
    args = {
        "nfold": 4,
        "num_boost_round": 40,
        "early_stopping_rounds": 8,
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


def _reference_line(z, y):
    slope = max(0.0, np.cov(z, y, bias=True)[0, 1] / np.var(z))
    return slope, y.mean() - slope * z.mean()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(TRANSFORMS))
@pytest.mark.parametrize("n_repeats", [1, 2])
def test_matches_manually_transformed_labels(device, name, n_repeats):
    X, y = _signed_zero_inflated()
    spec = ModelSpec("robust", dict(TREE), target_transform=name, target_transform_params=TRANSFORMS[name])
    ens = _fit([spec], X, y, device, n_repeats=n_repeats)
    manual = _fit([ModelSpec("robust", dict(TREE))], X, _apply(name, y).astype(np.float32), device, n_repeats=n_repeats)

    folds = [ens.fold_ids_] if n_repeats == 1 else list(ens.repeated_fold_ids_)
    y64 = y.astype(np.float64)
    oof = np.zeros(len(y))
    test_pred = np.zeros(len(y))
    for r, fids in enumerate(folds):
        fold_models = manual.family_boosters_[0][r * 4 : (r + 1) * 4]
        preds = np.array([b.predict(X, num_iteration=b.best_iteration) for b in fold_models])
        z = preds[fids, np.arange(len(y))]
        for f in range(4):
            slope, intercept = _reference_line(z[fids != f], y64[fids != f])
            oof[fids == f] += (slope * z[fids == f] + intercept) / n_repeats
        slope, intercept = _reference_line(z, y64)
        np.testing.assert_allclose(ens.family_stats_[0]["target_calibration"][r], (slope, intercept), rtol=1e-4)
        test_pred += (slope * preds.mean(axis=0) + intercept) / n_repeats
    np.testing.assert_allclose(ens.oof_raw_[:, 0], oof, atol=1e-4)
    sel = ens.selection_
    np.testing.assert_allclose(ens.predict(X), sel.weights[0] * test_pred + sel.intercept, atol=1e-4)
    assert ens.family_stats_[0]["target_transform"] == name


@pytest.mark.parametrize("device", DEVICES)
def test_mixed_specs_roundtrip_and_row_consistency(device, tmp_path):
    X, y = _signed_zero_inflated(seed=1)
    specs = [
        ModelSpec("raw", dict(TREE)),
        ModelSpec("asinh", dict(TREE), target_transform="asinh", target_transform_params={"scale": 0.5}),
        ModelSpec("asinh_wide", dict(TREE), target_transform="asinh", target_transform_params={"scale": 5.0}),
        ModelSpec("clip", dict(TREE), target_transform="clip", target_transform_params={"lo": -1.0, "hi": 1.0}),
        ModelSpec("huber", {**TREE, "objective": "huber"}),
    ]
    ens = _fit(specs, X, y, device)
    # A candidate that is not transformed is not affected by the others.
    alone = _fit(specs[:1], X, y, device)
    np.testing.assert_array_equal(ens.oof_raw_[:, 0], alone.oof_raw_[:, 0])

    pred = ens.predict(X)
    np.testing.assert_allclose(np.concatenate([ens.predict(X[i : i + 1]) for i in range(20)]), pred[:20], rtol=1e-6)
    order = np.random.default_rng(0).permutation(len(y))
    np.testing.assert_allclose(ens.predict(X[order]), pred[order], rtol=1e-6)

    np.testing.assert_allclose(pickle.loads(pickle.dumps(ens)).predict(X), pred, rtol=1e-9)
    booster = ens.to_booster()
    np.testing.assert_allclose(booster.predict(X), pred, rtol=1e-6, atol=1e-9)
    booster.save_model(tmp_path / "model.txt")
    np.testing.assert_allclose(flc.Booster(model_file=tmp_path / "model.txt").predict(X), pred, rtol=1e-6, atol=1e-9)

    # Every selector sees the same calibrated columns; keep only the transformed ones.
    ens.select("mean")
    np.testing.assert_allclose(
        ens.predict(X),
        np.mean([np.mean([b.predict(X, num_iteration=b.best_iteration) for b in fb], axis=0)
                 for fb in ens.family_boosters_], axis=0) + ens.selection_.intercept,
        rtol=1e-5, atol=1e-6,
    )  # fmt: skip


@pytest.mark.parametrize("device", DEVICES)
def test_constant_transformed_target_predicts_the_mean(device):
    X, y = _signed_zero_inflated(seed=2)
    y = np.clip(y, -3.0, 3.0)
    spec = ModelSpec("c", dict(TREE), target_transform="clip", target_transform_params={"lo": 10.0, "hi": 11.0})
    ens = _fit([spec], X, y, device)
    slope, intercept = ens.family_stats_[0]["target_calibration"][0]
    assert slope == 0.0
    np.testing.assert_allclose(intercept, y.astype(np.float64).mean(), rtol=1e-9)
    np.testing.assert_allclose(ens.predict(X), y.mean(), atol=1e-5)


def test_l2_stacking_and_compression_accept_transformed_specs():
    X, y = _signed_zero_inflated(seed=4)
    specs = [
        ModelSpec("raw", {"max_depth": 1, "num_leaves": 2, "learning_rate": 0.1}),
        ModelSpec(
            "asinh",
            {"max_depth": 1, "num_leaves": 2, "learning_rate": 0.1},
            target_transform="asinh",
            target_transform_params={"scale": 0.5},
        ),
    ]
    ens = _fit(specs, X, y, meta_learner="gbdt_residual")
    pred = ens.predict(X)
    np.testing.assert_allclose(pickle.loads(pickle.dumps(ens)).predict(X), pred, rtol=1e-9)
    if ens.l2_applied_:
        assert not ens._l2_is_hybrid_
    linear = _fit(specs, X, y)
    compressed = linear.compress("auto")
    np.testing.assert_allclose(np.ravel(compressed.predict(X)), linear.predict(X), atol=1e-2)


@pytest.mark.parametrize(
    ("transform", "params"),
    [
        ("asinh", None),
        ("asinh", {"scale": 0.0}),
        ("asinh", {"scale": -1.0}),
        ("asinh", {"scale": float("inf")}),
        ("asinh", {"scale": float("nan")}),
        ("asinh", {"scale": 1.0, "lo": 0.0}),
        ("clip", {"lo": 0.0}),
        ("clip", {"lo": 1.0, "hi": 1.0}),
        ("clip", {"lo": -float("inf"), "hi": 1.0}),
        ("log1p", {"scale": 1.0}),
        (None, {"scale": 1.0}),
        ("sinh", None),
    ],
)
def test_invalid_parameters(transform, params):
    with pytest.raises(ValueError, match="target_transform|Target transform"):
        ModelSpec("bad", target_transform=transform, target_transform_params=params)


def test_specs_changed_after_construction_are_checked_again():
    X, y = _signed_zero_inflated(n=200)
    for name, params in [("asihn", {"scale": 1.0}), ("asinh", {"scale": -1.0}), (None, {"scale": 1.0})]:
        spec = ModelSpec("m", target_transform="asinh", target_transform_params={"scale": 1.0})
        spec.target_transform, spec.target_transform_params = name, params
        with pytest.raises(ValueError, match="target_transform|Target transform"):
            _fit([spec], X, y)


def test_unsupported_combinations():
    X, y = _signed_zero_inflated(n=200)
    kw = {"target_transform": "asinh", "target_transform_params": {"scale": 1.0}}
    for params, extra in [
        ({"objective": "huber"}, {}),
        ({"reg_sqrt": True}, {}),
        ({"linear_tree": True}, {}),
        ({"model_shrink_rate": 0.1}, {}),
        ({"nesterov": True}, {}),
        ({}, {"rows": flc.Subsample(0.5)}),
    ]:
        with pytest.raises((ValueError, flc.basic.FalcataError), match="asinh|target transform"):
            _fit([ModelSpec("bad", params, **extra, **kw)], X, y)
    for params in ({"model_shrink_rate": 0.1}, {"nesterov": True}):
        # refused up front, so also when a time limit would have skipped the spec
        with pytest.raises(ValueError, match="model_shrink_rate or nesterov"):
            _fit([ModelSpec("raw", {}), ModelSpec("bad", params, **kw)], X, y, time_limit=0.45)
    with pytest.raises(ValueError, match="requires task='regression'"):
        DiverseEnsemble(task="binary", specs=[ModelSpec("bad", **kw)], nfold=3).fit(X, (y > 0).astype(np.float32))


def test_objective_spelling_and_base_objective():
    X, y = _signed_zero_inflated(n=300)
    kw = {"target_transform": "asinh", "target_transform_params": {"scale": 1.0}}

    def fit(base_objective, spec_params):
        base = {"num_threads": 2, "objective": base_objective}
        ens = DiverseEnsemble(
            task="regression", specs=[ModelSpec("t", spec_params, **kw)], base_params=base, device_type="cpu",
            nfold=3, num_boost_round=10, include_oblique=False, feature_interactions=False, groupby_aggs=False,
        )  # fmt: skip
        return ens.fit(X, y).oof_raw_

    np.testing.assert_array_equal(fit("l2", {"objective": "l2"}), fit("regression", {}))
    np.testing.assert_array_equal(fit("l2", {}), fit("regression", {"objective": "mse"}))
    with pytest.raises(ValueError, match="huber"):
        fit("huber", {})


@pytest.mark.parametrize("device", DEVICES)
def test_random_configurations_match_reference_calibration(device):
    """Fixed-seed subset of the fuzz run: weights of the calibration, folds, dtypes and tree settings vary."""
    rng = np.random.default_rng(11)
    for _ in range(6):
        n = int(rng.integers(60, 500))
        X, y = _signed_zero_inflated(n, int(rng.integers(1 << 30)), int(rng.integers(2, 9)))
        X = X.astype(rng.choice([np.float32, np.float64]))
        if rng.random() < 0.5:
            X[:, -1] = rng.integers(0, 5, size=n)
        nfold = int(rng.integers(2, 6))
        fids = rng.permutation(np.arange(n) % nfold)
        if rng.random() < 0.5:
            name, params = "asinh", {"scale": float(10.0 ** rng.uniform(-3, 3))}
        else:
            lo = float(rng.uniform(-3, 1))
            name, params = "clip", {"lo": lo, "hi": lo + float(rng.uniform(0.1, 4))}
        tree = {"num_leaves": int(rng.integers(2, 32)), "min_data_in_leaf": int(rng.integers(1, 20))}
        ens = _fit(
            [ModelSpec("raw", tree), ModelSpec("t", tree, target_transform=name, target_transform_params=params)],
            X, y, device, nfold=nfold, fold_ids=fids, num_boost_round=int(rng.integers(1, 30)),
        )  # fmt: skip
        slope, intercept = ens.family_stats_[1]["target_calibration"][0]
        # Undo the calibration of the fold models and redo it with numpy.
        if slope == 0.0:
            continue
        preds = np.array([b.predict(X, num_iteration=b.best_iteration) for b in ens.family_boosters_[1]])
        z = (preds[fids, np.arange(n)] - intercept) / slope
        y64 = y.astype(np.float64)
        for f in range(nfold):
            tr = fids != f
            s, a = _reference_line(z[tr], y64[tr])
            np.testing.assert_allclose(
                ens.oof_raw_[fids == f, 1], s * z[fids == f] + a, rtol=1e-3, atol=1e-3 * np.abs(y64).max()
            )
