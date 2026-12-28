# coding: utf-8
"""Tests of cross-fitted regression teachers with training-only features."""

import os
from functools import partial

import numpy as np
import pytest

import falcata as flc
from falcata.basic import FalcataError, _has_metal_predictor

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(os.getenv("TASK", "") != "cuda", reason="needs CUDA")),
    pytest.param("metal", marks=pytest.mark.skipif(not _has_metal_predictor(), reason="needs Metal")),
]


def _params(device, **extra):
    params = {
        "objective": "regression",
        "device_type": device,
        "num_leaves": 9,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "seed": 42,
        "num_threads": 2,
        "verbosity": -1,
    }
    if device == "cuda":
        params["cuda_plan"] = "auto,nonquant_deterministic:on"
    elif device == "cpu":
        params["force_col_wise"] = True  # otherwise timing chooses the histogram layout, which can change the last bits
    params.update(extra)
    return params


def _grouped_data(seed=34, n_folds=5, groups_per_fold=30, rows_per_group=8):
    """Noisy grouped observations; Z carries signal X lacks and is measured for a part of the rows."""
    rng = np.random.default_rng(seed)
    n = n_folds * groups_per_fold * rows_per_group
    groups = np.repeat(np.arange(n_folds * groups_per_fold), rows_per_group)
    fold_ids = groups % n_folds
    group_effect = rng.normal(size=n_folds * groups_per_fold)[groups]
    X = rng.normal(size=(n, 4)).astype(np.float32)
    hidden = X[:, 0] - 0.4 * X[:, 1] + 0.3 * group_effect
    Z = np.column_stack([hidden + 0.1 * rng.normal(size=n), rng.normal(size=n)]).astype(np.float32)
    y = (hidden + rng.normal(size=n)).astype(np.float32)
    available = rng.random(n) < 0.7
    return X, y, Z, available, groups, fold_ids


def _train(params, X, y, weight, rounds):
    data = flc.Dataset(X, label=y, weight=weight, params=params, free_raw_data=False)
    return flc.train(params, data, num_boost_round=rounds)


def _reference(X, y, Z, *, alpha, student_params, teacher_params, rounds, teacher_rounds, available, weight, folds):
    """Do the same with separate calls to train(), one teacher for every ordered pair of folds."""
    XZ = np.hstack([X, Z])
    n_folds = int(folds.max()) + 1

    def teach(excluded, target, fold):
        rows = np.flatnonzero(available & (folds == fold))
        if alpha == 0.0 or not rows.size:
            return
        train = np.flatnonzero(available & ~np.isin(folds, excluded))
        w = None if weight is None else weight[train]
        q = _train(teacher_params, XZ[train], y[train], w, teacher_rounds).predict(XZ[rows])
        target[rows] = ((1.0 - alpha) * y[rows].astype(np.float64) + alpha * q).astype(np.float32)

    oof = np.empty(len(y))
    for outer in range(n_folds):
        target = y.copy()
        for inner in range(n_folds):
            if inner != outer:
                teach([outer, inner], target, inner)
        train = np.flatnonzero(folds != outer)
        student = _train(student_params, X[train], target[train], None if weight is None else weight[train], rounds)
        oof[folds == outer] = student.predict(X[folds == outer])
    final_target = y.copy()
    for fold in range(n_folds):
        teach([fold], final_target, fold)
    return oof, final_target, _train(student_params, X, final_target, weight, rounds)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", range(6))
def test_matches_separate_training_calls(device, case):
    rng = np.random.default_rng(1000 + case)
    n, p, q = int(rng.integers(150, 500)), int(rng.integers(1, 6)), int(rng.integers(1, 4))
    n_folds = int(rng.integers(3, 6))
    dtype = [np.float32, np.float64][case % 2]
    X, Z = rng.normal(size=(n, p)).astype(dtype), rng.normal(size=(n, q)).astype(dtype)
    y = (X[:, 0] + Z[:, 0] + 0.3 * rng.normal(size=n)).astype(np.float32)
    extra = {}
    if case in (1, 4):
        X[:, 0] = rng.integers(0, 12, size=n)
        extra["categorical_feature"] = "0"
    if case in (2, 4):
        X[rng.random(X.shape) < 0.2] = np.nan
        Z[rng.random(Z.shape) < 0.2] = np.nan
    if case == 5:
        extra.update({"bagging_fraction": 0.7, "bagging_freq": 1, "feature_fraction": 0.8})
    weight = rng.random(n).astype(np.float32) if case in (0, 3, 4) else None
    available = rng.random(n) < 0.8 if case != 3 else np.ones(n, dtype=bool)
    folds = rng.permutation(np.arange(n) % n_folds)
    alpha = float(rng.uniform(0.1, 1.0))
    student_params = _params(device, min_data_in_leaf=5, **extra)
    teacher_params = _params(device, min_data_in_leaf=5, num_leaves=15, **extra)
    result = flc.cross_fit_teacher(
        np.asfortranarray(X) if case % 2 else X,
        y,
        Z,
        alpha=alpha,
        student_params=student_params,
        teacher_params=teacher_params,
        num_boost_round=12,
        teacher_num_boost_round=9,
        z_available=available,
        weight=weight,
        fold_ids=folds,
    )
    oof, final_target, student = _reference(
        X,
        y,
        Z,
        alpha=alpha,
        student_params=student_params,
        teacher_params=teacher_params,
        rounds=12,
        teacher_rounds=9,
        available=available,
        weight=weight,
        folds=folds,
    )
    if device != "cuda":
        np.testing.assert_array_equal(result.final_targets, final_target)
        np.testing.assert_array_equal(result.oof_predictions, oof)
        np.testing.assert_array_equal(result.student.predict(X), student.predict(X))
    else:
        np.testing.assert_allclose(result.final_targets, final_target, rtol=0, atol=1e-5)
        np.testing.assert_allclose(result.oof_predictions, oof, rtol=0, atol=1e-4)
        np.testing.assert_allclose(result.student.predict(X), student.predict(X), rtol=0, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("changed", ["labels", "privileged", "availability"])
def test_outer_fold_cannot_change_its_own_predictions(device, changed):
    X, y, Z, available, groups, folds = _grouped_data()
    settings = {
        "alpha": 0.7,
        "student_params": _params(device),
        "teacher_params": _params(device),
        "num_boost_round": 50,
        "teacher_num_boost_round": 50,
        "groups": groups,
        "fold_ids": folds,
    }
    outer = 2
    held_out = folds == outer
    before = flc.cross_fit_teacher(X, y, Z, z_available=available, **settings)
    y2, Z2, available2 = y.copy(), Z.copy(), available.copy()
    if changed == "labels":
        y2[held_out] += 10.0
    elif changed == "privileged":
        # also outside the old range and order, which would move bin boundaries that saw these rows
        Z2[held_out] = 100.0 * Z2[held_out][::-1] - 7.0
    else:
        available2[held_out] = ~available2[held_out]
    after = flc.cross_fit_teacher(X, y2, Z2, z_available=available2, **settings)

    np.testing.assert_array_equal(after.outer_targets[outer], before.outer_targets[outer])
    np.testing.assert_array_equal(after.oof_predictions[held_out], before.oof_predictions[held_out])
    assert after.fold_students[outer].model_to_string() == before.fold_students[outer].model_to_string()

    # Negative control: teachers that leave out only K, as the final student uses, do let the change through.
    def leaky_predictions(result):
        train = ~held_out
        student = _train(_params(device), X[train], result.final_targets[train], None, 50)
        return student.predict(X[held_out])

    assert np.abs(after.final_targets - before.final_targets)[~held_out].max() > 1e-3
    assert np.abs(leaky_predictions(after) - leaky_predictions(before)).max() > 1e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("how", ["alpha", "availability"])
def test_without_a_teacher_equals_hard_labels(device, how):
    X, y, Z, available, _, folds = _grouped_data()
    params = _params(device)
    result = flc.cross_fit_teacher(
        X,
        y,
        Z,
        alpha=0.0 if how == "alpha" else 0.7,
        z_available=available if how == "alpha" else np.zeros(len(y), dtype=bool),
        student_params=params,
        num_boost_round=20,
        fold_ids=folds,
        teacher_params=params,
    )
    assert result.stats["num_teacher_fits"] == 0
    np.testing.assert_array_equal(result.final_targets, y)
    for fold in range(5):
        train = folds != fold
        hard = _train(params, X[train], y[train], None, 20)
        np.testing.assert_array_equal(result.oof_predictions[~train], hard.predict(X[~train]))
    np.testing.assert_array_equal(result.student.predict(X), _train(params, X, y, None, 20).predict(X))


def test_final_labels_are_separate_from_the_outer_evaluation():
    X, y, Z, available, _, folds = _grouped_data()
    settings = {
        "alpha": 0.7,
        "student_params": _params("cpu"),
        "teacher_params": _params("cpu"),
        "num_boost_round": 20,
        "teacher_num_boost_round": 20,
        "z_available": available,
        "fold_ids": folds,
    }
    full = flc.cross_fit_teacher(X, y, Z, **settings)
    outer_only = flc.cross_fit_teacher(X, y, Z, final_student=False, **settings)
    assert full.stats["num_teacher_fits"] == 10 + 5
    assert outer_only.stats["num_teacher_fits"] == 10
    assert outer_only.student is None
    assert outer_only.final_targets is None
    np.testing.assert_array_equal(full.outer_targets, outer_only.outer_targets)
    np.testing.assert_array_equal(full.oof_predictions, outer_only.oof_predictions)
    for fold in range(5):
        taught = available & (folds != fold)
        assert np.isnan(full.outer_targets[fold][folds == fold]).all()
        assert (full.outer_targets[fold][taught] != full.final_targets[taught]).mean() > 0.9
        plain = ~available & (folds != fold)
        np.testing.assert_array_equal(full.outer_targets[fold][plain], y[plain])


@pytest.mark.parametrize("device", DEVICES)
def test_saved_student_predicts_from_x_alone(device, tmp_path):
    pd = pytest.importorskip("pandas")
    X, y, Z, available, groups, _ = _grouped_data()
    frame = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    frame["kind"] = pd.Categorical(np.where(X[:, 0] > 0, "up", "down"))
    privileged = pd.DataFrame(Z, columns=["later", "noise"])
    privileged["stage"] = np.where(Z[:, 0] > 1, 1, 2)
    result = flc.cross_fit_teacher(
        frame,
        y,
        privileged,
        alpha=0.5,
        student_params=_params(device),
        teacher_params=_params(device, categorical_feature=[4, 7]),  # "kind" and "stage" of [X, Z]
        num_boost_round=20,
        z_available=available,
        groups=groups,
    )
    path = tmp_path / "student.txt"
    result.student.save_model(path)
    loaded = flc.Booster(model_file=path)
    assert loaded.feature_name() == list(frame.columns)
    assert loaded.num_feature() == frame.shape[1]
    assert "later" not in path.read_text()
    np.testing.assert_array_equal(loaded.predict(frame), result.student.predict(frame))
    for fold, booster in enumerate(result.fold_students):
        rows = result.fold_ids == fold
        np.testing.assert_allclose(booster.predict(frame[rows]), result.oof_predictions[rows], rtol=0, atol=1e-12)


def test_oof_predictions_are_a_candidate_for_the_ensemble_selector():
    X, y, Z, available, groups, folds = _grouped_data()
    settings = {
        "student_params": _params("cpu"),
        "teacher_params": _params("cpu"),
        "num_boost_round": 40,
        "z_available": available,
        "groups": groups,
        "fold_ids": folds,
    }
    hard = flc.cross_fit_teacher(X, y, Z, alpha=0.0, **settings)
    taught = flc.cross_fit_teacher(X, y, Z, alpha=0.7, **settings)
    np.testing.assert_array_equal(taught.fold_ids, folds)
    candidates = np.column_stack([hard.oof_predictions, taught.oof_predictions])
    chosen = flc.select_ensemble_weights(candidates, y, task="regression", method="nn_ridge", fold_ids=taught.fold_ids)
    blend = candidates @ chosen.weights + chosen.intercept
    assert chosen.weights.shape == (2,)
    assert chosen.weights[1] > 0
    assert np.mean((blend - y) ** 2) <= np.mean((hard.oof_predictions - y) ** 2) + 1e-6


def test_folds_built_from_groups_or_seed_do_not_read_labels():
    X, y, Z, _, groups, _ = _grouped_data()
    settings = {"alpha": 0.5, "student_params": _params("cpu"), "teacher_params": _params("cpu")}
    settings.update(num_boost_round=2, teacher_num_boost_round=2, final_student=False)
    by_group = flc.cross_fit_teacher(X, y, Z, groups=groups.astype(str), nfold=4, **settings)
    assert by_group.fold_ids.max() == 3
    for group in np.unique(groups):
        assert np.unique(by_group.fold_ids[groups == group]).size == 1
    first = flc.cross_fit_teacher(X, y, Z, seed=3, **settings)
    second = flc.cross_fit_teacher(X, -5 * y, Z, seed=3, **settings)
    np.testing.assert_array_equal(first.fold_ids, second.fold_ids)
    assert np.bincount(first.fold_ids).tolist() == [240] * 5


def test_python_arguments_keep_their_meaning():
    X, y, Z, _, _, _ = _grouped_data()
    params = _params("cpu")
    n = len(X)
    settings = {"alpha": 0.5, "student_params": params, "teacher_params": params, "num_boost_round": 2, "nfold": 3}
    fit = partial(flc.cross_fit_teacher, X, y, Z, teacher_num_boost_round=2, final_student=False, **settings)
    # Equally large groups: ties are broken by the group ids, as in the other group splitters.
    ids = np.array([5, 0, 3, 2, 1, 4])[np.arange(n) % 6]
    expected = flc.GroupKFold(ids, k=3).fold_ids()
    np.testing.assert_array_equal(fit(groups=ids).fold_ids, expected)
    np.testing.assert_array_equal(fit(groups=[f"g{i}" for i in ids]).fold_ids, expected)
    assert (fit(seed=2**31).fold_ids != fit(seed=0).fold_ids).any()
    with pytest.raises(FalcataError, match="seed must be"):
        fit(seed=-1)
    with pytest.raises(ValueError, match="masked"):
        fit(groups=np.ma.array(ids, mask=ids == 2))
    unset = fit(student_params={**params, "num_iterations": None})
    assert unset.fold_students[0].num_trees() == 2
    with pytest.raises(ValueError, match="must not mix numpy times"):
        fit(groups=[np.datetime64("2020-01-01")] + ["a"] * (n - 1))
    codes = 2**24 + np.argsort(np.argsort(Z[:, :1], axis=0), axis=0)  # distinct as float64 only
    np.testing.assert_array_equal(
        flc.cross_fit_teacher(X, y, codes, **settings).outer_targets,
        flc.cross_fit_teacher(X, y, codes.astype(np.float64), **settings).outer_targets,
    )
    np.testing.assert_array_equal(
        flc.cross_fit_teacher(X, y, Z.astype(np.longdouble), **settings).outer_targets,
        flc.cross_fit_teacher(X, y, Z.astype(np.float64), **settings).outer_targets,
    )
    integers = np.where(X > 0, 2**24, 2**24 + 1).astype(np.int64)
    result = flc.cross_fit_teacher(integers, y, Z, groups=ids, teacher_num_boost_round=2, **settings)
    for fold, booster in enumerate(result.fold_students):
        rows = result.fold_ids == fold
        np.testing.assert_allclose(booster.predict(integers[rows]), result.oof_predictions[rows], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="masked"):
        flc.cross_fit_teacher(np.ma.array(X, mask=X > 1), y, Z, alpha=0.5)
    days = ids.astype("datetime64[D]").astype("datetime64[ns]")
    np.testing.assert_array_equal(fit(groups=days).fold_ids, expected)
    days[4] = np.datetime64("NaT", "ns")
    with pytest.raises(ValueError, match="row 4 has none"):
        fit(groups=days)
    mask = np.arange(n) % 3 > 0
    first = fit(z_available=mask)
    for same in (mask.astype(int), mask.astype(object), mask.tolist()):
        np.testing.assert_array_equal(first.oof_predictions, fit(z_available=same).oof_predictions)
    for bad in (np.full(n, np.nan), np.full(n, "False"), np.array([None, True] * n, dtype=object)[:n], np.full(n, 2)):
        with pytest.raises(ValueError, match="z_available must be True or False"):
            fit(z_available=bad)
    with pytest.raises(ValueError, match="row 0 has none"):
        fit(groups=[np.nan] + ["nan"] * (n - 1))


def test_categorical_frames():
    pd = pytest.importorskip("pandas")
    X, y, Z, _, _, folds = _grouped_data()
    level = np.random.default_rng(1).integers(0, 20, size=len(X))
    params = _params("cpu", categorical_feature=[X.shape[1]])
    # Z would be coded with the levels of all folds
    for ordered in (False, True):
        with pytest.raises(ValueError, match="Z must not have pandas categorical"):
            flc.cross_fit_teacher(X, y, pd.DataFrame({"a": pd.Categorical(level, ordered=ordered)}), alpha=0.5)
    # fixed codes are used as given
    result = flc.cross_fit_teacher(
        X,
        y,
        level[:, None],
        alpha=0.5,
        student_params=_params("cpu"),
        teacher_params=params,
        num_boost_round=5,
        teacher_num_boost_round=5,
        fold_ids=folds,
    )
    assert np.isfinite(result.oof_predictions).all()


def test_rejects_what_it_cannot_train():
    X, y, Z, _, groups, folds = _grouped_data()
    good = {"alpha": 0.5, "student_params": _params("cpu"), "teacher_params": _params("cpu"), "num_boost_round": 2}

    def fails(match, error=FalcataError, X=X, y=y, Z=Z, **changes):
        with pytest.raises(error, match=match):
            flc.cross_fit_teacher(X, y, Z, **{**good, **changes})

    split_group = folds.copy()
    split_group[0] = (split_group[0] + 1) % 5
    fails("must stay in one fold", fold_ids=split_group, groups=groups)
    fails("need 3 to 255 folds", fold_ids=folds % 2)
    fails("need 3 to 255 folds", nfold=2)
    fails("need 3 to 255 folds", nfold=10**9)
    fails("unique groups", groups=groups % 4)
    fails("has no rows", fold_ids=np.where(folds == 1, 0, folds))
    fails("fold_ids has 5 folds", fold_ids=folds, nfold=4)
    fails("alpha must lie", alpha=1.5)
    fails("alpha must lie", alpha=float("nan"))
    fails("squared loss", student_params=_params("cpu", objective="binary"))
    fails("squared loss", teacher_params=_params("cpu", objective="regression_l1"))
    fails("early_stopping_round", student_params=_params("cpu", early_stopping_round=5))
    fails("early_stopping_round", teacher_params=_params("cpu", early_stopping_round=5))
    bad_label = y.copy()
    bad_label[3] = np.nan
    fails("label of row 3", y=bad_label)
    fails("weight of row 0", weight=-np.ones(len(y)))
    fails("zero weight", weight=(folds == 0).astype(float), fold_ids=folds)
    # Z was measured in two folds only: leaving both out leaves nothing to train the teacher on
    fails("without folds 0 and 1 only 0 rows", fold_ids=folds, z_available=folds < 2)
    fails("num_class=1", teacher_params=_params("cpu", num_class=2, task="predict"))
    fails("label of row 0", y=np.full(len(X), 2e38))
    fails("teacher needs 2147483648", teacher_params=_params("cpu", min_data_in_leaf=2**30))
    fails("diverged", teacher_params=_params("cpu", learning_rate=10.0), teacher_num_boost_round=60)
    for missing in (np.nan, None):
        some = groups.astype(object)
        some[5] = missing
        fails("row 5 has none", ValueError, groups=some, fold_ids=folds)
    fails("one entry per row", ValueError, weight=np.ones(3))
    fails("same rows", ValueError, Z=Z[:-1])
    fails("integers", ValueError, fold_ids=folds + 0.5)
    scipy_sparse = pytest.importorskip("scipy.sparse")
    fails("sparse", TypeError, X=scipy_sparse.csr_matrix(X))
