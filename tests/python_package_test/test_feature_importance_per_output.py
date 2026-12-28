"""``Booster.feature_importance(per_output=True)``: one row of importances per raw output of the model.

The reference is independent of the C++ code: models with one tree per output are read back from ``dump_model()``, and
the gains of vector-leaf models are recomputed from the training rows.
"""

from os import getenv

import numpy as np
import pytest
import scipy.sparse

import falcata as flc

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(getenv("TASK", "") != "cuda", reason="needs a CUDA build")),
]


def _params(device, **extra):
    return {"device_type": device, "verbose": -1, "num_threads": 4, "num_leaves": 15, "min_data_in_leaf": 5, **extra}


def _splits(node):
    if "split_index" in node:
        yield node
        yield from _splits(node["left_child"])
        yield from _splits(node["right_child"])


def _reference(booster, importance_type, num_iteration=-1):
    model = booster.dump_model(num_iteration=num_iteration)
    per_iteration = model["num_tree_per_iteration"]
    out = np.zeros((per_iteration, booster.num_feature()))
    for i, tree in enumerate(model["tree_info"]):
        for node in _splits(tree["tree_structure"]):
            if node["split_gain"] > 0:
                out[i % per_iteration, node["split_feature"]] += node["split_gain"] if importance_type == "gain" else 1
    return out


def _check(booster, num_output, iteration=-1):
    for importance_type in ("split", "gain"):
        got = booster.feature_importance(importance_type, iteration=iteration, per_output=True)
        assert got.shape == (num_output, booster.num_feature())
        assert got.dtype == (np.int32 if importance_type == "split" else np.float64)
        # dump_model prints the gains with 6 or more digits
        np.testing.assert_allclose(got, _reference(booster, importance_type, iteration), rtol=1e-5)
        total = booster.feature_importance(importance_type, iteration=iteration)
        np.testing.assert_allclose(got.sum(axis=0), total, rtol=0 if importance_type == "split" else 1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_each_target_is_driven_by_its_own_feature(device):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 20)).astype(np.float32)
    Y = X[:, :8] + 0.1 * rng.normal(size=(2000, 8)).astype(np.float32)
    params = _params(device, objective="multi_regression", num_class=8)
    booster = flc.train(params, flc.Dataset(X, label=Y), 10)
    _check(booster, 8)
    assert booster.feature_importance("gain", per_output=True).argmax(axis=1).tolist() == list(range(8))


@pytest.mark.parametrize("device", DEVICES)
def test_iteration_limit_and_best_iteration(device):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1000, 6))
    booster = flc.train(
        _params(device, objective="multiclass", num_class=3), flc.Dataset(X, rng.integers(0, 3, 1000)), 7
    )
    for iteration in (0, 1, 3, 7, 100):
        _check(booster, 3, iteration)
    booster.best_iteration = 2
    np.testing.assert_array_equal(
        booster.feature_importance("gain", per_output=True),
        booster.feature_importance("gain", iteration=2, per_output=True),
    )


@pytest.mark.parametrize("objective", ["regression", "binary"])
def test_single_output_has_one_row_equal_to_the_total(objective):
    rng = np.random.default_rng(2)
    X = rng.normal(size=(500, 4))
    booster = flc.train(_params("cpu", objective=objective), flc.Dataset(X, X[:, 1] > 0), 5)
    for importance_type in ("split", "gain"):
        np.testing.assert_array_equal(
            booster.feature_importance(importance_type, per_output=True),
            booster.feature_importance(importance_type)[np.newaxis],
        )


def test_merged_shuffled_reloaded_and_constant_trees(tmp_path):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(600, 5))
    y = rng.integers(0, 3, 600)  # class 3 is empty: its trees are constant
    params = _params("cpu", objective="multiclass", num_class=4)
    first = flc.train(params, flc.Dataset(X, y), 4)
    second = flc.train(params, flc.Dataset(X[:, ::-1].copy(), y), 3)
    expected = first.feature_importance("gain", per_output=True) + second.feature_importance("gain", per_output=True)
    merged = flc.train(params, flc.Dataset(X[:, ::-1].copy(), y), 3, init_model=first)
    _check(merged, 4)
    assert not merged.feature_importance("split", per_output=True)[3].any()

    from falcata.basic import _LIB, _safe_call  # noqa: PLC0415

    combined = flc.Booster(model_str=first.model_to_string())
    _safe_call(_LIB.FLC_BoosterMerge(combined._handle, second._handle))
    _check(combined, 4)
    np.testing.assert_allclose(combined.feature_importance("gain", per_output=True), expected, rtol=1e-5)
    combined.shuffle_models()
    _check(combined, 4)
    np.testing.assert_allclose(combined.feature_importance("gain", per_output=True), expected, rtol=1e-5)
    combined.save_model(tmp_path / "model.txt")
    _check(flc.Booster(model_file=tmp_path / "model.txt"), 4)


def test_composite_boosters_add_their_tree_components():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(600, 5))
    y = np.argmax(X[:, :3] + 0.5 * rng.normal(size=(600, 3)), axis=1)
    params = _params("cpu", objective="multiclass", num_class=3)
    primary = flc.train(params, flc.Dataset(X, y), 4)
    secondary = flc.train({**params, "linear_tree": True}, flc.Dataset(X, y, params={"linear_tree": True}), 2)
    additive = flc.Booster.create_composite_additive(primary, secondary)
    families = flc.train(_params("cpu", objective="multi_regression", num_class=2), flc.Dataset(X, X[:, :2]), 3)
    second_level = flc.train(_params("cpu", objective="regression"), flc.Dataset(rng.normal(size=(600, 8)), y), 3)
    stack = flc.Booster.create_composite_l2_stack(families, second_level, weights=[0.5, 0.5], top_col_indices=[4])
    for importance_type in ("split", "gain"):
        got = additive.feature_importance(importance_type, per_output=True)
        parts = [b.feature_importance(importance_type, per_output=True) for b in (primary, secondary)]
        np.testing.assert_allclose(got, parts[0] + parts[1], rtol=1e-12)
        np.testing.assert_allclose(got.sum(axis=0), additive.feature_importance(importance_type), rtol=1e-12)
        got = stack.feature_importance(importance_type, per_output=True)
        np.testing.assert_array_equal(got, stack.feature_importance(importance_type)[np.newaxis])


def test_falb_without_gains_counts_every_split_and_has_no_gain():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(500, 5))
    booster = flc.train(_params("cpu", objective="multiclass", num_class=3), flc.Dataset(X, rng.integers(0, 3, 500)), 4)
    loaded = flc.Booster(model_bin=booster.model_to_binary())
    for importance_type in ("split", "gain"):
        got = loaded.feature_importance(importance_type, per_output=True)
        np.testing.assert_allclose(got.sum(axis=0), loaded.feature_importance(importance_type), rtol=1e-12)
    np.testing.assert_array_equal(
        loaded.feature_importance("split", per_output=True), booster.feature_importance("split", per_output=True)
    )


def _vector_leaf_reference(booster, X, Y, weight, learning_rate):
    """Gain of every split on every target, from the rows (squared loss, no regularization)."""
    num_target = Y.shape[1]
    out = np.zeros((num_target, X.shape[1]))
    leaves = booster.predict(X, pred_leaf=True, device="cpu").reshape(len(X), -1)
    score = np.tile(np.average(Y, axis=0, weights=weight), (len(X), 1))

    for i, tree in enumerate(booster.dump_model()["tree_info"]):
        residual = weight[:, None] * (Y - score)

        def rows(node, i=i):
            if "leaf_index" in node:
                return np.flatnonzero(leaves[:, i] == node["leaf_index"])
            return np.concatenate([rows(node["left_child"]), rows(node["right_child"])])

        def gain(index, residual=residual):
            return residual[index].sum(axis=0) ** 2 / weight[index].sum()

        for node in _splits(tree["tree_structure"]):
            left, right = rows(node["left_child"]), rows(node["right_child"])
            out[:, node["split_feature"]] += gain(left) + gain(right) - gain(np.concatenate([left, right]))
        for leaf in np.unique(leaves[:, i]):
            index = leaves[:, i] == leaf
            score[index] += learning_rate * residual[index].sum(axis=0) / weight[index].sum()
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weighted", [False, True])
def test_vector_leaf_gain_is_each_targets_own_gain(device, weighted):
    rng = np.random.default_rng(5)
    X = rng.normal(size=(2000, 10))
    Y = X[:, :4] * [1.0, 2.0, 3.0, 0.5] + 0.1 * rng.normal(size=(2000, 4))
    weight = rng.uniform(0.2, 2.0, 2000).astype(np.float32) if weighted else None
    params = _params(
        device,
        objective="multi_regression",
        num_class=4,
        tree_mode="vector_leaf",
        lambda_l2=0.0,
        learning_rate=0.1,
        quant_mode="none",
    )
    booster = flc.train(params, flc.Dataset(X, label=Y, weight=weight), 4)
    got = booster.feature_importance("gain", per_output=True)
    assert got.shape == (4, 10)
    np.testing.assert_allclose(got.sum(axis=0), booster.feature_importance("gain"), rtol=1e-12)
    reference = _vector_leaf_reference(booster, X, Y, np.ones(2000) if weight is None else weight.astype(float), 0.1)
    np.testing.assert_allclose(got, reference, rtol=1e-3, atol=1e-5 * reference.max())
    reloaded = flc.Booster(model_str=booster.model_to_string())
    np.testing.assert_allclose(reloaded.feature_importance("gain", per_output=True), got, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("extra", [{}, {"sketch_method": "random_proj", "sketch_outputs": 4}], ids=["full", "sketch"])
def test_vector_leaf_multiclass_adds_up_to_the_total(device, extra):
    rng = np.random.default_rng(6)
    X = rng.normal(size=(2000, 8))
    y = np.argmax(X[:, :6] + 0.2 * rng.normal(size=(2000, 6)), axis=1)
    params = _params(device, objective="multiclass", num_class=6, tree_mode="vector_leaf", **extra)
    booster = flc.train(params, flc.Dataset(X, y), 8)
    got = booster.feature_importance("gain", per_output=True)
    assert (got >= 0).all()
    np.testing.assert_allclose(got.sum(axis=0), booster.feature_importance("gain"), rtol=1e-12)
    assert got.argmax(axis=1).tolist() == list(range(6))


def test_sketched_vector_leaf_splits_the_recorded_gain():
    # above 16 targets the recorded gain is measured on a sketch of the gradients; identical targets still get equal parts
    rng = np.random.default_rng(9)
    X = rng.normal(size=(400, 3))
    y = np.sign(X[:, 1])
    params = _params("cpu", objective="multi_regression", num_class=17, tree_mode="vector_leaf")
    booster = flc.train(params, flc.Dataset(X, label=np.tile(y[:, None], 17)), 2)
    got = booster.feature_importance("gain", per_output=True)
    np.testing.assert_allclose(got, np.tile(booster.feature_importance("gain") / 17, (17, 1)), rtol=1e-9)


def test_vector_leaf_importance_in_a_callback_does_not_change_the_model():
    # model_shrink_rate is pending on the leaves until a dump; early stopping returns to an earlier iteration
    X = np.random.default_rng(11).normal(size=(200, 1))
    params = _params(
        "cpu",
        objective="multi_regression",
        num_class=2,
        tree_mode="vector_leaf",
        num_leaves=2,
        learning_rate=0.5,
        model_shrink_rate=0.6,
        early_stopping_round=60,
    )
    label = np.c_[np.sign(X[:, 0]), np.zeros(200)]
    seen = []

    def fit(callbacks):
        train = flc.Dataset(X, label=label)
        booster = flc.train(params, train, 120, valid_sets=[flc.Dataset(X, -label, train)], callbacks=callbacks)
        return booster.model_to_string()

    query = lambda env: seen.append(env.model.feature_importance("gain", iteration=1, per_output=True))  # noqa: E731
    assert fit([query]) == fit([])
    assert len(seen) > 50
    np.testing.assert_array_equal(seen, [seen[0]] * len(seen))
    assert seen[0][0, 0] > 0
    assert seen[0][1, 0] == 0


@pytest.mark.parametrize("importance_type", ["split", "gain"])
def test_iteration_limits_past_the_end(importance_type):
    X = np.random.default_rng(12).normal(size=(500, 3))
    booster = flc.train(_params("cpu", objective="multi_regression", num_class=2), flc.Dataset(X, X[:, :2]), 3)
    expected = booster.feature_importance(importance_type, iteration=3)
    limit = np.iinfo(np.int32).max
    np.testing.assert_array_equal(booster.feature_importance(importance_type, iteration=limit), expected)
    assert booster.dump_model(num_iteration=limit)["tree_info"] == booster.dump_model()["tree_info"]
    per_output = booster.feature_importance(importance_type, iteration=limit, per_output=True)
    np.testing.assert_allclose(per_output.sum(axis=0), expected, rtol=1e-6)


def test_vector_leaf_falb_needs_the_leaf_weights():
    rng = np.random.default_rng(10)
    X = rng.normal(size=(500, 4))
    params = _params("cpu", objective="multi_regression", num_class=2, tree_mode="vector_leaf")
    booster = flc.train(params, flc.Dataset(X, label=X[:, :2] * [1, 2]), 3)

    def load(**kwargs):
        return flc.Booster(model_bin=booster.model_to_binary(**kwargs))

    full = load(with_stats=True, with_diagnostics=True)
    np.testing.assert_allclose(
        full.feature_importance("gain", per_output=True), booster.feature_importance("gain", per_output=True), rtol=1e-6
    )
    with pytest.raises(flc.basic.FalcataError, match="needs its leaf weights or counts"):
        load(with_stats=False, with_diagnostics=True).feature_importance("gain", per_output=True)
    assert not load(with_stats=False).feature_importance("gain", per_output=True).any()


def test_vector_leaf_split_importance_per_output_is_an_error():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(300, 4))
    params = _params("cpu", objective="multi_regression", num_class=2, tree_mode="vector_leaf")
    booster = flc.train(params, flc.Dataset(X, label=X[:, :2]), 2)
    with pytest.raises(flc.basic.FalcataError, match="every split serves all 2 outputs"):
        booster.feature_importance("split", per_output=True)
    assert booster.feature_importance("split").sum() > 0


def _random_case(seed):
    rng = np.random.default_rng(seed)
    n, f, k = int(rng.integers(60, 600)), int(rng.integers(1, 12)), int(rng.integers(2, 7))
    X = rng.normal(size=(n, f)).astype(rng.choice([np.float32, np.float64]))
    num_cat = int(rng.integers(0, 2)) if f > 1 else 0
    if num_cat:
        X[:, 0] = rng.integers(0, 12, n)
    if rng.random() < 0.4:
        X[rng.random((n, f)) < 0.2] = np.nan
    if rng.random() < 0.3:
        X = scipy.sparse.csr_matrix(np.where(rng.random((n, f)) < 0.6, 0, X))
    objective = str(rng.choice(["multi_regression", "multiclass", "multiclassova"]))
    vector_leaf = num_cat == 0 and objective != "multiclassova" and rng.random() < 0.35
    y = rng.normal(size=(n, k)) if objective == "multi_regression" else rng.integers(0, k, n)
    extra = {
        "objective": objective,
        "num_class": k,
        "num_leaves": int(rng.integers(2, 32)),
        "min_data_in_leaf": int(rng.integers(1, 10)),
        "lambda_l2": float(rng.choice([0.0, 1.0])),
        "seed": seed,
    }
    if vector_leaf:
        extra["tree_mode"] = "vector_leaf"
    weight = rng.uniform(0.1, 3, n) if rng.random() < 0.4 else None
    dataset = flc.Dataset(X, label=y, weight=weight, categorical_feature=[0] if num_cat else "auto")
    return dataset, extra, int(rng.integers(1, 7)), k, vector_leaf


def check_random_case(seed, device):
    """Compare one random model with the reference."""
    dataset, extra, rounds, k, vector_leaf = _random_case(seed)
    booster = flc.train(_params(device, **extra), dataset, rounds)
    for iteration in (-1, max(1, rounds // 2)):
        if vector_leaf:
            got = booster.feature_importance("gain", iteration=iteration, per_output=True)
            assert got.shape == (k, booster.num_feature())
            assert (got >= 0).all()
            total = booster.feature_importance("gain", iteration=iteration)
            np.testing.assert_allclose(got.sum(axis=0), total, rtol=1e-12)
        else:
            _check(booster, k, iteration)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(12))
def test_random_models_match_the_reference(seed, device):
    check_random_case(seed, device)
