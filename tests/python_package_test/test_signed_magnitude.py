# coding: utf-8
"""Two-model signed magnitude candidate of ``ModelSpec`` (L2 size times cross-entropy direction)."""

import ctypes
import os
import pickle

import numpy as np
import pytest

import falcata as flc
from falcata import (
    DiverseEnsemble,
    ModelSpec,
    SignedMagnitude,
    build_signed_magnitude_targets,
)
from falcata.basic import _has_metal_predictor
from falcata.signed_magnitude import train_signed_magnitude

HAS_CUDA = os.environ.get("TASK", "") == "cuda"
HAS_METAL = _has_metal_predictor()
DEVICES = ["cpu"] + (["cuda"] if HAS_CUDA else []) + (["metal"] if HAS_METAL else [])
TREE = {"num_leaves": 7, "learning_rate": 0.1, "min_data_in_leaf": 10}


def _data(n=900, seed=0, n_features=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features)).astype(np.float32)
    X[rng.random(X.shape) < 0.1] = np.nan
    size = np.exp(0.7 * np.nan_to_num(X[:, 0])) * rng.gamma(2.0, 0.5, size=n)
    up = rng.random(n) < 1.0 / (1.0 + np.exp(-2.0 * np.nan_to_num(X[:, 1])))
    y = np.where(up, size, -size)
    y[rng.random(n) < 0.3] = 0.0
    return X, y.astype(np.float32)


def _combine(size, margin, cap=None):
    m = np.maximum(size, 0.0)
    if cap is not None:
        m = np.minimum(m, cap)
    return m * (2.0 / (1.0 + np.exp(-margin)) - 1.0)


def _fit(specs, X, y, device="cpu", **kwargs):
    base = {"num_threads": 2}
    if device == "cuda":
        base["cuda_plan"] = "auto,nonquant_deterministic:on"
    args = {
        "nfold": 3,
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
    base.update(args.pop("base", {}))
    ens = DiverseEnsemble(task="regression", specs=specs, base_params=base, device_type=device, **args)
    return ens.fit(X, y, fold_ids=fold_ids)


def _train_head(X, rows, label, weight, objective, device, rounds):
    params = {
        "objective": objective,
        "verbose": -1,
        "num_threads": 2,
        "device_type": device,
    }
    ds = flc.Dataset(X, label=label, weight=weight, params={"verbose": -1, "max_bin": 255}).construct()
    sub = ds.subset(np.flatnonzero(rows))
    return flc.train({**params, **TREE}, sub, num_boost_round=rounds)


@pytest.mark.parametrize("device", DEVICES)
def test_three_group_check(device):
    # https://github.com/MechaFauna-ai/Falcata/issues/1071: the group means are -0.2, 0.2 and 0
    y = np.tile(
        np.array([-3, 1, 1, 0, 0, 3, -1, -1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        1000,
    )
    X = np.tile(np.repeat(np.arange(3.0), 5), 1000).reshape(-1, 1)
    size_y, direction_y, direction_w = build_signed_magnitude_targets(y)
    params = {
        "num_leaves": 3,
        "learning_rate": 0.25,
        "verbose": -1,
        "device_type": device,
    }
    size = flc.train({**params, "objective": "regression"}, flc.Dataset(X, size_y), 80)
    on = direction_w > 0
    direction = flc.train(
        {**params, "objective": "cross_entropy"},
        flc.Dataset(X[on], direction_y[on], weight=direction_w[on]),
        80,
    )
    groups = np.arange(3.0).reshape(-1, 1)
    model = flc.Booster.create_signed_magnitude(size, direction)
    # Metal accumulates training gradients/histograms in single precision (~4.1e-6 diff vs FP64).
    tol = 1e-5 if device == "metal" else 1e-7
    np.testing.assert_allclose(model.predict(groups), [-0.199999988, 0.199999988, 1.35e-11], atol=tol)
    np.testing.assert_allclose(model.predict(groups), [-0.2, 0.2, 0.0], atol=tol)


@pytest.mark.parametrize("device", DEVICES)
def test_folds_match_two_separately_trained_models(device):
    X, y = _data()
    fids = (np.arange(len(y)) % 3).astype(np.uint8)
    ens = _fit(
        [ModelSpec("signed", dict(TREE), signed_magnitude=True)],
        X,
        y,
        device,
        fold_ids=fids,
        n_repeats=1,
    )
    oof = np.empty(len(y))
    for f in range(3):
        tr, va = fids != f, fids == f
        size = _train_head(X, tr, np.abs(y), None, "regression", device, 25)
        # in double, as the candidate does: a last-bit difference can flip a near-equal split
        magnitude = np.abs(y).astype(np.float64)
        weight = (magnitude / magnitude[tr & (y != 0)].mean()).astype(np.float32)
        direction = _train_head(
            X,
            tr & (y != 0),
            (y > 0).astype(np.float32),
            weight,
            "cross_entropy",
            device,
            25,
        )
        oof[va] = _combine(size.predict(X[va]), direction.predict(X[va], raw_score=True))
    np.testing.assert_allclose(ens.oof_raw_[:, 0], oof, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("extra", [[], [ModelSpec("direct", dict(TREE))]])
def test_ensemble_predictions_agree_everywhere(device, extra, tmp_path):
    X, y = _data()
    signed = ModelSpec("signed", dict(TREE), signed_magnitude=SignedMagnitude(cap=3.0))
    ens = _fit([signed, *extra], X, y, device, n_repeats=2, meta_learner="linear")
    assert ens.selection_.weights[0] > 0
    pred = ens.predict(X)
    assert np.isfinite(pred).all()
    np.testing.assert_array_equal(np.concatenate([ens.predict(X[i : i + 1]) for i in range(30)]), pred[:30])
    perm = np.random.default_rng(1).permutation(len(y))
    np.testing.assert_array_equal(ens.predict(X[perm]), pred[perm])
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(ens)).predict(X), pred)
    bst = ens.to_booster()
    for name in ("model.txt", "model.falb"):
        bst.save_model(str(tmp_path / name))
        np.testing.assert_array_equal(flc.Booster(model_file=str(tmp_path / name)).predict(X), pred)
    np.testing.assert_allclose(ens.compress("auto").predict(X), pred, rtol=1e-6, atol=1e-6)
    if device in ("cuda", "metal"):
        if device == "cuda":
            assert bst._trained_on_cuda()
            for name in ("model.txt", "model.falb"):
                assert flc.Booster(model_file=str(tmp_path / name))._trained_on_cuda()
        else:
            assert bst._trained_on_metal()
            for name in ("model.txt", "model.falb"):
                assert flc.Booster(model_file=str(tmp_path / name))._trained_on_metal()
            # Verify via C API telemetry that Metal actually executed all rows without CPU fallback.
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
                bst._handle,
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
        np.testing.assert_allclose(
            bst.predict(X, device=device), pred, rtol=1e-6, atol=1e-5 if device == "metal" else 1e-9
        )
        np.testing.assert_array_equal(bst.predict(X, device=device, deterministic=True), pred)
        np.testing.assert_array_equal(ens.predict(X, device=device, deterministic=True), pred)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", ["all_zero", "one_sign", "zero_fold", "one_sign_fold"])
def test_degenerate_targets(device, case):
    X, y = _data(400)
    fids = (np.arange(len(y)) % 3).astype(np.uint8)
    if case == "all_zero":
        y[:] = 0.0
    elif case == "one_sign":
        y = -np.abs(y) - 0.5
    elif case == "zero_fold":
        # folds 1 and 2 have no direction at all, so the model of fold 0 has nothing to learn it from
        y[fids != 0] = 0.0
    else:
        y[fids != 0] = np.abs(y[fids != 0])
    ens = _fit(
        [ModelSpec("signed", dict(TREE), signed_magnitude=True)],
        X, y, device, fold_ids=fids, n_repeats=1, early_stopping_rounds=5,
    )  # fmt: skip
    oof = ens.oof_raw_[:, 0]
    assert np.isfinite(oof).all()
    assert np.isfinite(ens.predict(X)).all()
    if case == "all_zero":
        np.testing.assert_allclose(oof, 0.0, atol=1e-12)
    elif case == "one_sign":
        assert (oof < 0).all()
    elif case == "zero_fold":
        np.testing.assert_allclose(oof[fids == 0], 0.0, atol=1e-12)
    else:
        assert (oof[fids == 0] >= 0).all()


def test_soft_targets_and_weights():
    y = np.array([2.0, -4.0, 0.0, 1.0], dtype=np.float32)
    w = np.array([1.0, 0.5, 2.0, 0.0], dtype=np.float32)
    size, direction, direction_w = build_signed_magnitude_targets(y, weight=w)
    np.testing.assert_array_equal(size, [2, 4, 0, 1])
    np.testing.assert_array_equal(direction, [1, 0, 0.5, 1])
    np.testing.assert_array_equal(direction_w, [2, 2, 0, 0])
    with pytest.raises(flc.basic.FalcataError, match="weights >= 0"):
        build_signed_magnitude_targets(y, weight=-w)
    up, down = np.array([3.0, 0.0, 6.0]), np.array([1.0, 0.0, 2.0])
    size, direction, direction_w = build_signed_magnitude_targets(positive=up, negative=down, cap=5.0)
    np.testing.assert_array_equal(size, [4, 0, 5])
    np.testing.assert_allclose(direction, [0.75, 0.5, 0.9])
    np.testing.assert_array_equal(direction_w, [4, 0, 5])


def test_soft_magnitudes_reduce_to_the_signed_target():
    X, y = _data(500)
    specs = [
        ModelSpec("signed", dict(TREE), signed_magnitude=True, archetype=0),
    ]
    split = SignedMagnitude(positive=np.maximum(y, 0), negative=np.maximum(-y, 0))
    a = _fit(specs, X, y)
    b = _fit([ModelSpec("signed", dict(TREE), signed_magnitude=split, archetype=0)], X, y)
    np.testing.assert_array_equal(a.oof_raw_, b.oof_raw_)


def test_cap_bounds_predictions():
    X, y = _data(500)
    ens = _fit(
        [ModelSpec("signed", dict(TREE), signed_magnitude=SignedMagnitude(cap=0.5))],
        X,
        y,
    )
    assert np.abs(ens.oof_raw_).max() <= 0.5


def test_other_candidates_do_not_change():
    X, y = _data(500)
    direct = ModelSpec("direct", dict(TREE))
    alone = _fit([direct], X, y)
    both = _fit([direct, ModelSpec("signed", dict(TREE), signed_magnitude=True)], X, y)
    np.testing.assert_array_equal(alone.oof_raw_[:, 0], both.oof_raw_[:, 0])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["fast", "nested"])
def test_stacker_keeps_the_signed_member(device, mode):
    # stumps cannot fit the interaction, so the second level has something to add
    X, y = _data(1200)
    Z = np.nan_to_num(X)
    y = (y + Z[:, 2] + np.sign(Z[:, 3] * Z[:, 4])).astype(np.float32)
    stump = {"max_depth": 1, "num_leaves": 2, "learning_rate": 0.1}
    specs = [
        ModelSpec("signed", dict(stump), signed_magnitude=True),
        ModelSpec("direct", dict(stump)),
    ]
    ens = _fit(
        specs,
        X,
        y,
        device,
        meta_learner="gbdt_residual",
        l2_eval_mode=mode,
        n_repeats=1,
    )
    assert ens.l2_applied_
    assert len(ens._l2_signed_entries) == 1
    pred = ens.predict(X)
    assert np.isfinite(pred).all()
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(ens)).predict(X), pred)
    np.testing.assert_array_equal(ens.predict(X[::-1]), pred[::-1])
    np.testing.assert_allclose(ens.predict(X, offset=1.0), pred + 1.0, rtol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("link", ["poisson", "reg_sqrt"])
def test_blends_with_link_families_on_the_target_scale(device, link):
    X, y = _data()
    if link == "poisson":
        y = np.abs(y)
    params = {"objective": "poisson"} if link == "poisson" else {"reg_sqrt": True}
    inverse = np.exp if link == "poisson" else (lambda z: np.sign(z) * z * z)
    specs = [
        ModelSpec("signed", dict(TREE), signed_magnitude=True),
        ModelSpec("link", {**TREE, **params}),
        ModelSpec("direct", dict(TREE)),
        ModelSpec(
            "asinh",
            dict(TREE),
            target_transform="asinh",
            target_transform_params={"scale": 1.0},
        ),
    ]
    ens = _fit(specs, X, y, device, n_repeats=2)

    def columns(link_raw, others):
        out = np.array(others, dtype=np.float64)
        out[1] = inverse(link_raw)
        return out

    oof = columns(ens.oof_raw_[:, 1], ens.oof_raw_.T)
    raw = [
        np.mean([b.predict(X, raw_score=True) for b in fam], axis=0) if fam else None for fam in ens.family_boosters_
    ]
    raw[0] = ens._signed_models_[0].predict(X)
    families = columns(raw[1], raw)
    for method in ("mean", "nn_ridge", "caruana", "best"):
        res = ens.select(method)
        rmse = np.sqrt(np.mean((res.weights @ oof + res.intercept - y) ** 2))
        np.testing.assert_allclose(res.oof_metric, rmse, rtol=1e-9)
        pred = ens.predict(X)
        np.testing.assert_allclose(pred, res.weights @ families + res.intercept, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(ens)).predict(X), pred)
    ens.select("mean")
    with pytest.raises(ValueError, match="link"):
        ens.predict(X, offset=1.0)
    with pytest.raises(flc.basic.FalcataError, match="non-identity link"):
        ens.to_booster()


@pytest.mark.parametrize("device", DEVICES)
def test_stacker_with_signed_and_link_members(device):
    X, y = _data(1200)
    Z = np.nan_to_num(X)
    y = (y + Z[:, 2] + np.sign(Z[:, 3] * Z[:, 4])).astype(np.float32)
    stump = {"max_depth": 1, "num_leaves": 2, "learning_rate": 0.1}
    specs = [
        ModelSpec("signed", dict(stump), signed_magnitude=True),
        ModelSpec("sqrt", {**stump, "reg_sqrt": True}),
    ]
    ens = _fit(
        specs,
        X,
        y,
        device,
        meta_learner="gbdt_residual",
        l2_eval_mode="fast",
        n_repeats=1,
    )
    assert ens.l2_applied_
    assert len(ens._l2_signed_entries) == len(ens._l2_link_entries) == 1
    pred = ens.predict(X)
    assert np.mean((pred - y) ** 2) < np.var(y)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(ens)).predict(X), pred)
    with pytest.raises(ValueError, match="link"):
        ens.predict(X, offset=1.0)


def test_noisy_gradients_do_not_give_a_zero_target_a_direction():
    X, y = _data(400)
    params = {**TREE, "langevin": True, "diffusion_temperature": 0.001}
    fids = (np.arange(len(y)) % 3).astype(np.uint8)
    y = np.where(fids == 0, y, 0.0).astype(np.float32)  # only the model of fold 0 has no direction to learn
    ens = _fit(
        [ModelSpec("signed", params, signed_magnitude=True)], X, y, fold_ids=fids, n_repeats=1, selector="mean"
    )  # fmt: skip
    np.testing.assert_array_equal(ens.oof_raw_[fids == 0, 0], 0.0)
    ens = _fit(
        [ModelSpec("signed", params, signed_magnitude=True)],
        X,
        np.zeros_like(y),
        selector="mean",
    )
    np.testing.assert_array_equal(ens.oof_raw_[:, 0], 0.0)
    np.testing.assert_array_equal(ens.predict(X), 0.0)


def test_query_groups_are_refused_and_padding_is_not_counted():
    X, y = _data(600)
    ens = _fit(
        [ModelSpec("signed", dict(TREE), signed_magnitude=True)], X, y, num_boost_round=50, early_stopping_rounds=3
    )  # fmt: skip
    assert ens.selected_trees_ == ens.family_stats_[0]["effective_trees"] <= ens.family_stats_[0]["trees_trained"]
    grouped = flc.Dataset(X, y, group=[300, 300]).construct()
    c_args = ens._prepare_group_c_arrays([0], grouped, {"objective": "regression", "verbose": -1})
    with pytest.raises(flc.basic.FalcataError, match="query groups"):
        flc.signed_magnitude.train_signed_magnitude(
            grouped,
            [np.arange(600) % 3],
            SignedMagnitude(),
            c_args,
            nfold=3,
            num_boost_round=5,
            early_stopping_rounds=0,
        )


def test_min_delta_applies_to_both_heads():
    X, y = _data(600)
    params = {**TREE, "early_stopping_min_delta": 10.0}
    ens = _fit(
        [ModelSpec("signed", params, signed_magnitude=True, early_stopping_rounds=5)],
        X,
        y,
        n_repeats=1,
    )
    assert ens.family_stats_[0]["effective_trees"] == 2 * 3  # nothing after the first round improves by 10


@pytest.mark.parametrize("objective", ["l2", "mse", "regression_l2"])
def test_objective_spelling(objective):
    X, y = _data(400)
    a = _fit([ModelSpec("signed", dict(TREE), signed_magnitude=True)], X, y)
    b = _fit(
        [ModelSpec("signed", {**TREE, "objective": objective}, signed_magnitude=True)],
        X,
        y,
    )
    np.testing.assert_array_equal(a.oof_raw_, b.oof_raw_)


def test_patience_from_the_parameters_reaches_both_heads():
    X, y = _data(600)
    a = _fit(
        [ModelSpec("signed", {**TREE, "early_stopping_round": 5}, signed_magnitude=True)],
        X,
        y,
        num_boost_round=60,
    )
    b = _fit(
        [ModelSpec("signed", dict(TREE), signed_magnitude=True, early_stopping_rounds=5)],
        X,
        y,
        num_boost_round=60,
    )
    np.testing.assert_array_equal(a.oof_raw_, b.oof_raw_)
    assert a.family_stats_[0]["trees_trained"] == b.family_stats_[0]["trees_trained"]


def test_constant_labels_compile_to_a_constant_model():
    X, _ = _data(300)
    ens = _fit(
        [ModelSpec("signed", dict(TREE), signed_magnitude=True)],
        X,
        np.full(len(X), 2.5, dtype=np.float32),
    )
    pred = ens.predict(X)
    np.testing.assert_allclose(pred, 2.5, rtol=1e-6)
    np.testing.assert_array_equal(ens.to_booster().predict(X), pred)
    np.testing.assert_allclose(ens.compress("auto").predict(X), pred, rtol=1e-6)
    assert ens.to_booster().feature_importance("split").sum() == 0


def test_compress_with_engineered_features():
    X, y = _data()
    ens = _fit(
        [ModelSpec("signed", dict(TREE), signed_magnitude=True)],
        X,
        y,
        feature_interactions=True,
    )
    pred = ens.predict(X)
    compressed = flc.compress(ens, "auto")
    np.testing.assert_allclose(compressed.predict(X), pred, rtol=1e-6, atol=1e-6)


def _heads(X, y):
    size_y, direction_y, direction_w = build_signed_magnitude_targets(y)
    params = {"verbose": -1, "num_threads": 2, **TREE}
    size = flc.train({**params, "objective": "regression"}, flc.Dataset(X, size_y), 10)
    direction = flc.train(
        {**params, "objective": "cross_entropy"},
        flc.Dataset(X, direction_y, weight=direction_w),
        10,
    )
    return size, direction


def test_categories_survive_the_binary_format(tmp_path):
    pd = pytest.importorskip("pandas")
    X, y = _data()
    codes = np.random.default_rng(0).integers(0, 4, size=len(y))
    y = (y + 2.0 * (codes == 1)).astype(np.float32)
    df = pd.DataFrame(
        {
            "num": X[:, 0],
            "cat": pd.Categorical(np.array(list("abcd"))[codes], categories=list("abcd")),
        }
    )
    model = flc.Booster.create_signed_magnitude(*_heads(df, y))
    pred = model.predict(df)
    other = df.assign(cat=df["cat"].cat.reorder_categories(list("dcba")))
    for name in ("model.txt", "model.falb"):
        model.save_model(str(tmp_path / name))
        loaded = flc.Booster(model_file=str(tmp_path / name))
        assert loaded.pandas_categorical == model.pandas_categorical
        np.testing.assert_array_equal(loaded.predict(other), pred)


def test_sparse_input_and_tree_counts():
    sp = pytest.importorskip("scipy.sparse")
    X, y = _data()
    X = np.nan_to_num(X)
    ens = _fit([ModelSpec("signed", dict(TREE), signed_magnitude=True)], X, y, n_repeats=1)
    np.testing.assert_allclose(ens.predict(sp.csr_matrix(X)), ens.predict(X), rtol=1e-12, atol=1e-12)
    assert ens.family_stats_[0]["effective_trees"] == ens.signed_magnitude_boosters_[0][0].num_trees() == 2 * 3 * 25


def test_reordered_columns():
    pd = pytest.importorskip("pandas")
    X, y = _data()
    df = pd.DataFrame(X, columns=list("abcde"))
    ens = _fit([ModelSpec("signed", dict(TREE), signed_magnitude=True)], df, y)
    pred = ens.predict(df)
    np.testing.assert_array_equal(ens.predict(df[list("ecabd")]), pred)
    with pytest.raises(flc.basic.FalcataError, match="feature names"):
        ens.predict(df[list("ecabd")], validate_features=True)


def test_heads_need_the_right_outputs():
    X, y = _data()
    size, direction = _heads(X, y)
    train = {"verbose": -1, "num_threads": 2, **TREE}
    ds = {"data": X, "label": np.abs(y)}
    root = flc.train({**train, "objective": "regression", "reg_sqrt": True}, flc.Dataset(**ds), 5)
    forest = flc.train(
        {**train, "boosting": "rf", "bagging_freq": 1, "bagging_fraction": 0.5},
        flc.Dataset(**ds),
        5,
    )
    pairs = (
        (root, direction),
        (forest, direction),
        (size, size),
        (direction, direction),
    )

    def folds(head):
        return flc.merge_boosters([head, head], strided_members=True)

    merged = [(folds(a), folds(b)) for a, b in pairs if a is not forest]
    flc.Booster.create_signed_magnitude(folds(size), folds(direction))
    for bad in (*pairs, *merged):
        with pytest.raises(flc.basic.FalcataError, match="signed magnitude|Signed magnitude"):
            flc.Booster.create_signed_magnitude(*bad)


def test_heads_need_the_same_feature_order():
    pd = pytest.importorskip("pandas")
    X, y = _data()
    df = pd.DataFrame(X[:, :2], columns=["a", "b"])
    size, _ = _heads(df, y)
    _, direction = _heads(df[["b", "a"]], y)
    with pytest.raises(flc.basic.FalcataError, match="feature names"):
        flc.Booster.create_signed_magnitude(size, direction)


def test_best_iterations_are_respected():
    X, y = _data()
    size, direction = _heads(X, y)
    size.best_iteration, direction.best_iteration = 5, 3
    expected = _combine(size.predict(X), direction.predict(X, raw_score=True))
    model = flc.Booster.create_signed_magnitude(size, direction)
    assert model.num_trees() == 8
    np.testing.assert_allclose(model.predict(X), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("path", ["native", "fallback", "compressed"])
def test_offset_is_added_once(path):
    X, y = _data()
    ens = _fit(
        [ModelSpec("direct", dict(TREE)), ModelSpec("signed", dict(TREE), signed_magnitude=True)],
        X, y, meta_learner="linear",
    )  # fmt: skip
    if path == "fallback":
        ens._hybrid_booster_ = None  # what more than 256 signed terms lead to
    elif path == "compressed":
        ens.compress("auto")
    pred = ens.predict(X)
    offset = np.linspace(-1.0, 1.0, len(y))
    np.testing.assert_allclose(ens.predict(X, offset=offset), pred + offset, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ens.predict(X, exposure=np.exp(offset)), pred + offset, rtol=1e-9, atol=1e-9)
    with pytest.raises(ValueError, match="number of rows"):
        ens.predict(X, offset=offset[:7])
    with pytest.raises(ValueError, match="at most one"):
        ens.predict(X, offset=offset, exposure=np.exp(offset))


def test_spec_objective_overrides_the_base():
    X, y = _data()
    spec = ModelSpec("signed", {**TREE, "objective": "regression"}, signed_magnitude=True)
    plain = _fit([ModelSpec("signed", dict(TREE), signed_magnitude=True)], X, y)
    np.testing.assert_array_equal(_fit([spec], X, y, base={"objective": "huber"}).predict(X), plain.predict(X))


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("compress", [False, True])
def test_device_input_gives_device_output(compress):
    cupy = pytest.importorskip("cupy")
    X, y = _data()
    ens = _fit([ModelSpec("signed", dict(TREE), signed_magnitude=True)], X, y, "cuda")
    pred = ens.predict(X)
    if compress:
        ens.compress("auto")
    for kwargs in ({}, {"device": "cuda"}):
        on_device = ens.predict(cupy.asarray(X), **kwargs)
        assert isinstance(on_device, cupy.ndarray)
        np.testing.assert_allclose(cupy.asnumpy(on_device), pred, rtol=1e-6, atol=1e-6)


def test_hybrid_arguments():
    X, y = _data()
    size, direction = _heads(X, y)
    term = flc.Booster.create_signed_magnitude(size, direction)
    pred = term.predict(X)
    make = flc.Booster.create_composite_hybrid
    alone = make(
        signed_magnitude_terms=[(term, 0.5)],
        scalar_intercept=1.0,
        num_raw_features=5,
        objective="regression",
    )
    np.testing.assert_allclose(alone.predict(X), 0.5 * pred + 1.0, rtol=1e-12)
    for bad in (
        {"objective": "poisson"},
        {"objective": "regression sqrt"},
        {"num_raw_features": 42},
        {"temperature": 2.0},
        {"is_binary": True},
    ):
        with pytest.raises(ValueError, match="signed_magnitude_terms|num_raw_features"):
            make(signed_magnitude_terms=[(term, 1.0)], **bad)
    forest = flc.train(
        {"boosting": "rf", "bagging_freq": 1, "bagging_fraction": 0.5, "verbose": -1},
        flc.Dataset(X, y),
        5,
    )
    with pytest.raises(flc.basic.FalcataError, match="averages its trees"):
        make(primary=forest, signed_magnitude_terms=[(term, 1.0)])
    with pytest.raises(flc.basic.FalcataError, match="temperature"):
        make(primary=size, signed_magnitude_terms=[(term, 1.0)], temperature=2.0)
    both = make(primary=size, class_intercepts=[0.25], signed_magnitude_terms=[(term, 1.0)])
    np.testing.assert_allclose(both.predict(X), size.predict(X) + pred + 0.25, rtol=1e-12, atol=1e-12)
    for device in DEVICES:
        with pytest.raises(flc.basic.FalcataError, match="signed magnitude"):
            both.predict(X, pred_contrib=True, device=device)
    # an intercept added later must reach a base that keeps its own per class
    base = make(primary=size, class_intercepts=[0.25])
    shifted = flc.Booster._add_signed_magnitude_terms(base, [(term, 1.0)], 0.125, None)
    np.testing.assert_allclose(shifted.predict(X), size.predict(X) + pred + 0.375, rtol=1e-12, atol=1e-12)


def test_time_limit():
    X, y = _data(3000)
    ens = _fit(
        [ModelSpec("direct", dict(TREE)), ModelSpec("signed", dict(TREE), signed_magnitude=True)],
        X, y, num_boost_round=300, time_limit=1.0, n_repeats=4,
    )  # fmt: skip
    assert np.isfinite(ens.oof_raw_).all()
    assert np.isfinite(ens.predict(X)).all()


@pytest.mark.parametrize(
    ("kwargs", "params"),
    [
        ({"tomek": True}, {}),
        ({"target_transform": "log1p"}, {}),
        ({}, {"objective": "huber"}),
        ({}, {"linear_tree": True}),
        ({}, {"split_axis": "sparse_oblique"}),
        ({}, {"reg_sqrt": True}),
        ({}, {"model_shrink_rate": 0.1}),
        ({}, {"nesterov": True}),
        ({}, {"monotone_constraints": [1, 0, 0, 0, 0]}),
    ],
)
def test_unsupported_combinations(kwargs, params):
    X, y = _data(200)
    with pytest.raises((ValueError, flc.basic.FalcataError)):
        _fit(
            [ModelSpec("signed", {**TREE, **params}, signed_magnitude=True, **kwargs)],
            X,
            y,
        )


def test_specs_changed_after_construction_are_checked_again():
    X, y = _data(300)
    spec = ModelSpec("signed", dict(TREE))
    spec.signed_magnitude = True
    assert "signed_magnitude" in _fit([spec], X, y, num_boost_round=3).family_stats_[0]
    spec.target_transform, spec.target_transform_params = "clip", {"lo": -1.0, "hi": 1.0}
    with pytest.raises(ValueError, match="target_transform"):
        _fit([spec], X, y, num_boost_round=3)


def test_other_boosters_on_the_dataset_can_continue():
    X, y = _data(300)
    params = {"objective": "ordinal_cdf", "ordinal_thresholds": [-1.0, 0.0, 1.0], "tree_mode": "vector_leaf"}
    params.update(num_leaves=7, verbose=-1, num_threads=2)
    ds = flc.Dataset(X, label=y, params={"verbose": -1}, free_raw_data=False).construct()
    other = flc.Booster(params, ds)
    other.update()
    ens = DiverseEnsemble(task="regression", nfold=3)
    ens.specs_ = [ModelSpec("signed", dict(TREE), signed_magnitude=True)]
    arrays = ens._prepare_group_c_arrays([0], ds, {"objective": "regression", "verbose": -1, "num_threads": 2})
    folds = [(np.arange(len(y)) % 3).astype(np.uint8)]
    train_signed_magnitude(ds, folds, SignedMagnitude(), arrays, nfold=3, num_boost_round=3, early_stopping_rounds=0)
    other.update()  # refused if the Dataset looked as if its target had changed
    assert other.num_trees() == 2


def test_invalid_options():
    X, y = _data(200)
    for cap in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="cap"):
            SignedMagnitude(cap=cap)
    with pytest.raises(ValueError, match="both"):
        SignedMagnitude(positive=[1.0])
    with pytest.raises(TypeError, match="signed_magnitude"):
        ModelSpec("signed", signed_magnitude=3)
    short = SignedMagnitude(positive=[1.0], negative=[0.0])
    with pytest.raises(ValueError, match="positive"):
        _fit([ModelSpec("signed", dict(TREE), signed_magnitude=short)], X, y)
    with pytest.raises(ValueError, match="regression"):
        DiverseEnsemble(
            task="binary",
            specs=[ModelSpec("signed", dict(TREE), signed_magnitude=True)],
        ).fit(X, y > 0)
