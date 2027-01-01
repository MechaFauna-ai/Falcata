# coding: utf-8
"""``to_lightgbm()``: stock LightGBM predicts a converted model as Falcata does, or the conversion is refused."""

import os
import pickle
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import falcata as flc

lgb = pytest.importorskip("lightgbm", minversion="4.0")

# INTEROP_FUZZ_CASES=1000 runs a longer differential fuzz
FUZZ_CASES = int(os.environ.get("INTEROP_FUZZ_CASES", "80"))

SUPPORTED_OBJECTIVES = (
    "regression",
    "regression_l1",
    "huber",
    "fair",
    "poisson",
    "quantile",
    "mape",
    "gamma",
    "tweedie",
    "binary",
    "focal",
    "cross_entropy",
    "cross_entropy_lambda",
    "multiclass",
    "multiclassova",
    "lambdarank",
    "rank_xendcg",
    "custom",
)
UNSUPPORTED_OBJECTIVES = (
    "negative_binomial",
    "rmse_with_uncertainty",
    "distributional",
    "survival_cox",
    "survival_aft",
    "multi_label",
    "yetirank",
    "query_softmax",
)
# variants that change the trees or how they are trained, but not how a finished model predicts
VARIANTS = (
    {},
    {"boosting": "dart", "drop_rate": 0.3},
    {"boosting": "rf", "bagging_freq": 1, "bagging_fraction": 0.6},
    {"data_sample_strategy": "goss"},
    {"data_sample_strategy": "mvs", "bagging_freq": 1, "bagging_fraction": 0.7},
    {"extra_trees": True, "feature_fraction_bynode": 0.6},
    {"honest": True},
    {"tree_growth": "oblivious", "max_depth": 4},
    {"nesterov": True},
    {"pgbm_leaf_variance": True},
    {"missing_value_policy": "local_imputation"},
    {"missing_value_policy": "random_local_imputation"},
    {"path_smooth": 5.0, "lambda_l1": 0.1},
    {"max_bin": 15, "use_quantized_grad": True},
)


def _matrix(rng, n, d, n_cat):
    """Random rows with the values that take special paths: NaN, zeros, tiny, huge and infinite numbers."""
    X = rng.normal(size=(n, d)) * 10.0 ** rng.integers(-3, 4, size=d)
    X[:, :n_cat] = rng.integers(0, rng.integers(2, 60, size=max(n_cat, 1))[: n_cat or 1], size=(n, max(n_cat, 1)))[
        :, :n_cat
    ]
    X[rng.random(X.shape) < rng.choice([0.0, 0.1, 0.4])] = np.nan
    X[rng.random(X.shape) < rng.choice([0.0, 0.3])] = 0.0
    return X


def _hostile_rows(rng, X, n_cat):
    out = X[rng.integers(0, len(X), 120)].copy()
    special = np.array([np.nan, 0.0, -0.0, 1e-36, -1e-36, 1e-35, 1e-34, -1.0, 1e300, -1e300, np.inf, -np.inf])
    hit = rng.random(out.shape) < 0.25
    out[hit] = rng.choice(special, hit.sum())
    if n_cat:
        cats = np.array([np.nan, -1.0, -0.5, 0.5, 3.0, 61.0, 1000.0, 2.0**31 - 1, 2.0**31, 1e12, np.inf])
        hit = rng.random((len(out), n_cat)) < 0.4
        out[:, :n_cat][hit] = rng.choice(cats, hit.sum())
    return out


def _labels(rng, objective, X):
    signal = np.nan_to_num(X[:, -1] / (np.nanstd(X[:, -1]) + 1e-9)) + np.nan_to_num(X[:, 0] % 3) * 0.3
    signal = signal + rng.normal(scale=0.3, size=len(X))
    rank = np.argsort(np.argsort(signal)) / len(signal)
    if objective in ("binary", "focal"):
        return (rank > 0.6).astype(float)
    if objective in ("cross_entropy", "cross_entropy_lambda"):
        return rank
    if objective in ("multiclass", "multiclassova"):
        return np.minimum((rank * 3).astype(int), 2).astype(float)
    if objective in ("lambdarank", "rank_xendcg", "yetirank", "query_softmax"):
        return np.minimum((rank * 4).astype(int), 3).astype(float)
    if objective in ("poisson", "gamma", "tweedie", "negative_binomial", "survival_aft", "survival_cox"):
        return np.exp(np.clip(signal, -3, 3)) + (0.01 if objective == "gamma" else 0.0)
    return signal


def _train(rng, objective, variant, *, rounds=None):
    n, d = int(rng.integers(150, 600)), int(rng.integers(2, 9))
    n_cat = int(rng.integers(0, min(d, 4)))
    X = _matrix(rng, n, d, n_cat)
    y = _labels(rng, objective, X)
    params = {
        "objective": objective,
        "num_leaves": int(rng.integers(2, 40)),
        "min_data_in_leaf": int(rng.integers(1, 30)),
        "learning_rate": float(rng.choice([0.05, 0.3, 1.0])),
        "seed": int(rng.integers(1000)),
        "num_threads": 2,
        "device_type": "cuda" if os.environ.get("TASK") == "cuda" else "cpu",
        "verbose": -1,
        "use_missing": bool(rng.random() < 0.85),
        "zero_as_missing": bool(rng.random() < 0.2),
        **variant,
    }
    if objective in ("multiclass", "multiclassova"):
        params["num_class"] = 3
    if objective == "regression" and rng.random() < 0.3:
        params["reg_sqrt"] = True
    if objective in ("binary", "multiclassova") and rng.random() < 0.5:
        params["sigmoid"] = float(rng.choice([0.5, 2.0]))
    kwargs = {"weight": rng.uniform(0.2, 2.0, n) if rng.random() < 0.3 else None}
    if objective in ("lambdarank", "rank_xendcg", "yetirank", "query_softmax"):
        kwargs["group"] = [50] * (n // 50) + ([n % 50] if n % 50 else [])
    if objective == "custom":
        params["objective"] = lambda preds, data: (preds - data.get_label(), np.ones(len(preds)))
    data = flc.Dataset(
        X, label=y, categorical_feature=list(range(n_cat)), params=dict(params, objective="none"), **kwargs
    )
    return flc.train(params, data, rounds or int(rng.integers(1, 12))), X, n_cat


def _check_equivalent(rng, booster, X, n_cat, capfd=None):
    total = booster.current_iteration()
    start = int(rng.integers(0, total)) if rng.random() < 0.3 else 0
    count = int(rng.integers(1, total - start + 1)) if rng.random() < 0.3 else -1
    if capfd is not None:
        capfd.readouterr()
    converted = booster.to_lightgbm(num_iteration=count, start_iteration=start)
    if capfd is not None:
        printed = "".join(capfd.readouterr())
        assert "parameter" not in printed, printed  # "Ignoring unrecognized parameter ..."
    assert type(converted) is lgb.Booster
    # LightGBM divides by the row count of a leaf, so an empty one makes its contributions NaN
    counts = [line for line in booster.model_to_string().splitlines() if line.startswith("leaf_count=")]
    empty_leaf = any("0" in line.partition("=")[2].split() for line in counts)
    part = {"start_iteration": start, "num_iteration": count}
    for rows in (X, _hostile_rows(rng, X, n_cat)):
        for mode in ({}, {"raw_score": True}, {"pred_leaf": True}, {"pred_contrib": True}):
            if mode.get("pred_contrib") and empty_leaf:
                continue
            ours = booster.predict(rows, **mode, **part)
            theirs = converted.predict(rows, **mode)
            np.testing.assert_allclose(theirs, ours, rtol=1e-9, atol=1e-10, equal_nan=True, err_msg=str(mode))
    return converted


@pytest.mark.parametrize("seed", range(FUZZ_CASES))
def test_fuzz_converted_models_predict_the_same(seed, capfd, tmp_path):
    rng = np.random.default_rng([1154, seed])
    objective = SUPPORTED_OBJECTIVES[seed % len(SUPPORTED_OBJECTIVES)]
    variant = VARIANTS[int(rng.integers(len(VARIANTS)))]
    try:
        booster, X, n_cat = _train(rng, objective, variant)
    except flc.basic.FalcataError as err:  # a combination Falcata does not train
        pytest.skip(str(err))
    if objective == "multiclass" and variant.get("boosting") == "rf":  # LightGBM would apply a softmax to class shares
        with pytest.raises(flc.basic.FalcataError, match="class shares"):
            booster.to_lightgbm()
        assert booster.num_trees() == 0 or _stock_disagrees(booster, X, tmp_path)
        return
    _check_equivalent(rng, booster, X, n_cat, capfd)


_STOCK_SCRIPT = """
import sys
import lightgbm, numpy as np
data = np.load(sys.argv[1])
converted = lightgbm.Booster(model_file=sys.argv[2])
for raw_score in (False, True):
    theirs = converted.predict(data["X"], raw_score=raw_score, predict_disable_shape_check=True)
    ours = data["raw" if raw_score else "normal"]
    assert ours.shape == theirs.shape and np.allclose(ours, theirs, rtol=1e-6, atol=1e-6)
"""


def _stock_disagrees(booster, X, tmp_path):
    """Whether stock LightGBM, given the model text as it is, refuses it, predicts something else or crashes.

    A process of its own, because LightGBM 4.7.0 aborts on some of these models.
    """
    np.savez(tmp_path / "data.npz", X=X, normal=booster.predict(X), raw=booster.predict(X, raw_score=True))
    booster.save_model(tmp_path / "model.txt")
    command = [sys.executable, "-c", _STOCK_SCRIPT, str(tmp_path / "data.npz"), str(tmp_path / "model.txt")]
    return subprocess.run(command, capture_output=True, timeout=120, check=False).returncode != 0


@pytest.mark.parametrize("objective", UNSUPPORTED_OBJECTIVES)
def test_objectives_lightgbm_lacks_are_refused(rng_fixed_seed, objective, tmp_path):
    extra = {"num_class": 2} if objective == "multi_label" else {}
    rng = rng_fixed_seed
    X = rng.normal(size=(300, 4))
    y = _labels(rng, objective, X)
    if objective == "multi_label":
        y = np.column_stack([X[:, 0] > 0, X[:, 1] > 0]).astype(float)
    group = [50] * 6 if objective in ("yetirank", "query_softmax") else None
    params = {"objective": objective, "verbose": -1, "num_threads": 2, **extra}
    booster = flc.train(params, flc.Dataset(X, label=y, group=group), 3)
    with pytest.raises(flc.basic.FalcataError, match=f"no objective '{objective}'"):
        booster.to_lightgbm()
    assert _stock_disagrees(booster, X, tmp_path)


def test_trees_lightgbm_lacks_are_refused(rng_fixed_seed, tmp_path):
    rng = rng_fixed_seed
    X = rng.normal(size=(600, 5))
    y = X[:, 0] + X[:, 1] * X[:, 2]
    classes = np.digitize(y, [-0.5, 0.5])
    params = {"verbose": -1, "num_threads": 2}
    cases = [
        ("sparse oblique", {"objective": "regression", "split_axis": "sparse_oblique"}, y),
        ("vector_leaf", {"objective": "multiclass", "num_class": 3, "tree_mode": "vector_leaf"}, classes),
    ]
    for reason, extra, label in cases:
        booster = flc.train({**params, **extra}, flc.Dataset(X, label=label), 4)
        with pytest.raises(flc.basic.FalcataError, match=reason):
            booster.to_lightgbm()
        assert _stock_disagrees(booster, X, tmp_path)


def test_linear_leaves_are_refused(rng_fixed_seed, tmp_path):
    X = rng_fixed_seed.normal(size=(600, 3))
    booster = flc.train(
        {"objective": "regression", "linear_tree": True, "verbose": -1}, flc.Dataset(X, label=X[:, 0]), 4
    )
    with pytest.raises(flc.basic.FalcataError, match="linear leaves"):
        booster.to_lightgbm()
    # the two differ only for values beyond the float32 range
    assert not _stock_disagrees(booster, X, tmp_path)
    assert _stock_disagrees(booster, np.where(X > 1.5, np.inf, X), tmp_path)


def _scaled_leaves(booster, factor):
    """Return the booster with its leaf values multiplied, to reach margins that training rarely does."""

    def scale(line):
        name, sep, values = line.partition("=")
        if name != "leaf_value":
            return line
        return name + sep + " ".join(repr(float(v) * factor) for v in values.split())

    lines = [line for line in booster.model_to_string().splitlines() if not line.startswith("tree_sizes=")]
    return flc.Booster(model_str="\n".join(map(scale, lines)) + "\n")


@pytest.mark.parametrize("objective", [name for name in SUPPORTED_OBJECTIVES if name != "cross_entropy_lambda"])
def test_extreme_margins(rng_fixed_seed, objective):
    trained, X, _ = _train(rng_fixed_seed, objective, {"sigmoid": 1.0, "min_data_in_leaf": 5}, rounds=5)
    for factor in (30.0, 1e3, 1e5):
        booster = _scaled_leaves(trained, factor)
        converted = booster.to_lightgbm()
        for raw_score in (False, True):
            np.testing.assert_allclose(
                converted.predict(X, raw_score=raw_score),
                booster.predict(X, raw_score=raw_score),
                rtol=1e-9,
                atol=1e-10,
            )


def test_infinite_softplus_is_refused(tmp_path):
    X = np.arange(1000.0).reshape(-1, 1)
    data = flc.Dataset(X, label=X[:, 0] >= 500, weight=np.full(1000, 0.001))
    booster = flc.train({"objective": "cross_entropy_lambda", "learning_rate": 0.5, "verbose": -1}, data, 30)
    assert np.isfinite(booster.predict(X)).all()
    assert booster.predict(X, raw_score=True).max() > 709
    with pytest.raises(flc.basic.FalcataError, match="cross_entropy_lambda margins"):
        booster.to_lightgbm()
    assert _stock_disagrees(booster, X, tmp_path)
    np.testing.assert_allclose(booster.to_lightgbm(num_iteration=5).predict(X), booster.predict(X, num_iteration=5))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("objective", ["regression", "binary", "multi_regression"])
def test_training_stopped_on_out_of_bag_rows(rng_fixed_seed, objective, device):
    if device == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("needs a CUDA build")
    rng = rng_fixed_seed
    X = rng.normal(size=(1500, 5))
    signal = X[:, 0] + 0.5 * X[:, 1] * X[:, 2]
    noise = rng.normal(size=(1500, 3))
    y = signal + noise[:, 0]
    params = {
        "objective": objective,
        "device_type": device,
        "verbosity": -1,
        "num_threads": 2,
        "num_leaves": 7,
        "learning_rate": 0.2,
        "bagging_freq": 1,
        "bagging_fraction": 0.7,
        "oob_early_stopping_window": 5,
    }
    if objective == "binary":
        y = (y > 0).astype(np.float64)
    elif objective == "multi_regression":
        params["num_class"] = 3
        y = signal[:, None] * [0.0, 2.0, 0.5] + noise
    booster = flc.train(params, flc.Dataset(X, y), 300)
    stops = booster.oob_stop_iterations()
    assert 0 < stops.max() == booster.current_iteration() < 300
    if objective == "multi_regression":
        # the targets that stopped first go on with one-leaf trees
        assert stops.min() < stops.max()
        assert sum(tree["num_leaves"] == 1 for tree in booster.dump_model()["tree_info"]) == (stops.max() - stops).sum()
        with pytest.raises(flc.basic.FalcataError, match="multi_regression"):
            booster.to_lightgbm()
        # LightGBM lacks the objective, not the trees: without it, it must read them the same
        text = "".join(
            line
            for line in booster.model_to_string().splitlines(True)
            if not line.startswith(("objective=", "[objective:"))
        )
        booster = flc.Booster(model_str=text)
    _check_equivalent(rng, booster, X, 0)
    for stop in sorted(set(stops)):  # up to and after each target's stop
        for part in ({"num_iteration": int(stop)}, {"start_iteration": int(stop) - 1}):
            theirs = booster.to_lightgbm(**part).predict(X, raw_score=True)
            np.testing.assert_allclose(theirs, booster.predict(X, raw_score=True, **part), rtol=1e-9, atol=1e-10)


def test_estimator_that_stops_early_is_refused(rng_fixed_seed):
    X = rng_fixed_seed.normal(size=(300, 3))
    model = flc.FalcataClassifier(n_estimators=5, pred_early_stop=True, verbose=-1).fit(X, X[:, 0] > 0)
    with pytest.raises(flc.basic.FalcataError, match="pred_early_stop"):
        model.to_lightgbm()
    assert model.booster_.to_lightgbm().num_trees() == 5
    assert model.set_params(pred_early_stop="false").to_lightgbm().num_trees() == 5
    with pytest.raises(flc.basic.FalcataError, match="pred_early_stop"):
        model.set_params(pred_early_stop="true ").to_lightgbm()
    model.set_params(pred_early_stop=False).compress("born-again")
    with pytest.raises(flc.basic.FalcataError, match="compressed model"):
        model.to_lightgbm()


@pytest.mark.parametrize(
    "columns", [{"categorical_feature": "name:c"}, {"categorical_feature": "01"}, {"interaction_constraints": "[00,1]"}]
)
def test_column_parameters_of_a_file(tmp_path, columns):
    rng = np.random.default_rng(0)
    rows = np.column_stack([rng.normal(size=300), rng.normal(size=300), rng.integers(0, 4, 300)])
    rows[:, 0] += rows[:, 2]
    path = tmp_path / "train.csv"
    np.savetxt(path, rows, delimiter=",", header="y,a,c", comments="")
    params = {"header": True, "label_column": "name:y", "verbose": -1, **columns}
    booster = flc.train({"objective": "regression", **params}, flc.Dataset(str(path), params=params), 3)
    converted = booster.to_lightgbm()
    assert len(converted.dump_model()["tree_info"]) == 3
    np.testing.assert_allclose(converted.predict(rows[:, 1:]), booster.predict(rows[:, 1:]), rtol=1e-12)


@pytest.mark.parametrize("kind", ["intervals", "tuples"])
def test_categories_json_lacks_are_kept(rng_fixed_seed, kind):
    pd = pytest.importorskip("pandas")
    values = rng_fixed_seed.normal(size=400)
    bins = pd.cut(values, 8)
    if kind == "tuples":
        bins = bins.rename_categories([(b.left, b.right) for b in bins.categories])
    df = pd.DataFrame({"bin": bins, "x": rng_fixed_seed.normal(size=400)})
    booster = flc.train({"objective": "regression", "verbose": -1}, flc.Dataset(df, label=values), 5)
    with pytest.warns(UserWarning, match="cannot be saved as JSON"):
        converted = booster.to_lightgbm()
    np.testing.assert_allclose(converted.predict(df), booster.predict(df), rtol=1e-12)


def test_booster_still_in_training(rng_fixed_seed):
    X = rng_fixed_seed.normal(size=(500, 4))
    params = {"objective": "regression", "nesterov": True, "verbose": -1}
    data = flc.Dataset(X, label=X[:, 0] + X[:, 1] * X[:, 2])
    booster = flc.train(params, data, 15, keep_training_booster=True)
    for part in ({"num_iteration": 3}, {"start_iteration": 2}, {"start_iteration": 2, "num_iteration": 4}, {}):
        np.testing.assert_allclose(booster.to_lightgbm(**part).predict(X), booster.predict(X, **part), rtol=1e-12)
    booster.best_iteration = 1  # used only from the first iteration on, as in predict()
    for part in ({}, {"start_iteration": 2}):
        np.testing.assert_allclose(booster.to_lightgbm(**part).predict(X), booster.predict(X, **part), rtol=1e-12)


@pytest.mark.parametrize("name", ["back\\slash", "=x"])
def test_feature_names_lightgbm_changes_warn(rng_fixed_seed, name):
    X = rng_fixed_seed.normal(size=(200, 2))
    params = {"objective": "regression", "verbose": -1}
    booster = flc.train(params, flc.Dataset(X, label=X[:, 0], feature_name=[name, "b"]), 2)
    with pytest.warns(UserWarning, match="backslash or a control character"):
        converted = booster.to_lightgbm()
    np.testing.assert_allclose(converted.predict(X), booster.predict(X), rtol=1e-12)


def test_unreadable_feature_name_is_refused(rng_fixed_seed):
    X = rng_fixed_seed.normal(size=(200, 2))
    data = flc.Dataset(X, label=X[:, 0], feature_name=["=", "b"])
    booster = flc.train({"objective": "regression", "verbose": -1}, data, 2)
    with pytest.raises(flc.basic.FalcataError, match="feature name"):
        booster.to_lightgbm()


def test_noncanonical_sparse_input(rng_fixed_seed):
    sparse = pytest.importorskip("scipy.sparse")
    X = rng_fixed_seed.normal(size=(300, 3))
    booster = flc.train({"objective": "regression", "verbose": -1}, flc.Dataset(X, label=X[:, 0]), 5)
    full = sparse.csc_matrix(X)
    order = np.concatenate([np.arange(b, a, -1) - 1 for a, b in zip(full.indptr[:-1], full.indptr[1:])])  # noqa: B905
    reordered = sparse.csc_matrix((full.data[order], full.indices[order], full.indptr), shape=X.shape)
    expected = booster.predict(reordered)
    reordered.sum_duplicates()  # as the guide says
    np.testing.assert_allclose(booster.to_lightgbm().predict(reordered), expected, rtol=1e-12)


def test_empty_leaves_warn_about_contributions(rng_fixed_seed):
    X = rng_fixed_seed.normal(size=(200, 3))
    params = {
        "objective": "regression",
        "tree_growth": "oblivious",
        "max_depth": 6,
        "min_data_in_leaf": 1,
        "verbose": -1,
    }
    booster = flc.train(params, flc.Dataset(X, label=X[:, 0] + X[:, 1] * X[:, 2]), 4)
    with pytest.warns(UserWarning, match="NaN feature contributions"):
        converted = booster.to_lightgbm()
    assert np.isnan(converted.predict(X, pred_contrib=True)).any()
    assert np.isfinite(booster.predict(X, pred_contrib=True)).all()


def test_falb_without_statistics_warns(rng_fixed_seed):
    X = rng_fixed_seed.normal(size=(200, 3))
    booster = flc.train({"objective": "regression", "verbose": -1}, flc.Dataset(X, label=X[:, 0]), 3)
    bare = flc.Booster(model_str=booster.model_to_string())
    bare.model_from_binary(booster.model_to_binary(with_stats=False, with_diagnostics=False))
    with pytest.warns(UserWarning, match="without tree statistics") as caught:
        converted = bare.to_lightgbm()
    messages = " ".join(str(w.message) for w in caught)
    assert "feature importance of 0" in messages
    assert np.isnan(converted.predict(X, pred_contrib=True)).any()
    np.testing.assert_allclose(converted.predict(X), booster.predict(X), rtol=1e-12)
    complete = flc.Booster(model_str=booster.model_to_string())
    complete.model_from_binary(booster.model_to_binary(with_stats=True, with_diagnostics=True))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        complete.to_lightgbm()


def test_pools_and_composites_are_refused(rng_fixed_seed, tmp_path):
    X = rng_fixed_seed.normal(size=(500, 5))
    y = X[:, 0] + X[:, 1] * X[:, 2]
    params = {"objective": "regression", "verbose": -1, "num_threads": 2}
    pool = flc.ObliquePool(num_projections=16)
    booster = flc.train(params, flc.Dataset(pool.fit_transform(X), label=y), 4)
    booster.set_oblique_pool(pool)
    with pytest.raises(flc.basic.FalcataError, match="extra features inside the model"):
        booster.to_lightgbm()
    assert _stock_disagrees(booster, X, tmp_path)

    plain = flc.train(params, flc.Dataset(X, label=y), 4)
    composite = flc.Booster.create_composite_additive(plain, plain)
    with pytest.raises(flc.basic.FalcataError, match="composite"):
        composite.to_lightgbm()


def test_empty_models_are_refused(rng_fixed_seed):
    X = rng_fixed_seed.normal(size=(100, 2))
    booster = flc.Booster({"objective": "regression", "verbose": -1}, flc.Dataset(X, label=X[:, 0]))
    with pytest.raises(flc.basic.FalcataError, match="no trees"):
        booster.to_lightgbm()


def test_best_iteration_pandas_and_estimators(rng_fixed_seed):
    pd = pytest.importorskip("pandas")
    rng = rng_fixed_seed
    n = 400
    df = pd.DataFrame({"x y": rng.normal(size=n), "c": pd.Categorical(rng.choice(["u", "v", "w"], n))})
    y = df["x y"] + (df["c"] == "v") * 2
    booster = flc.train({"objective": "regression", "verbose": -1}, flc.Dataset(df, label=y), 6)
    booster.best_iteration = 4
    converted = booster.to_lightgbm()
    assert converted.num_trees() == 4
    # another category order in the frame: the converted model must carry the training categories
    shuffled = df.assign(c=df["c"].cat.reorder_categories(["w", "u", "v"]))
    np.testing.assert_array_equal(converted.predict(shuffled), booster.predict(df))
    assert converted.feature_name() == booster.feature_name()

    model = flc.FalcataClassifier(n_estimators=4, verbose=-1).fit(df, y > 1)
    np.testing.assert_allclose(model.to_lightgbm().predict(df), model.predict_proba(df)[:, 1], rtol=1e-14)


@pytest.mark.parametrize(
    "code",
    [
        "import lightgbm; assert lightgbm is falcata",
        "from lightgbm.sklearn import LGBMClassifier; assert LGBMClassifier is falcata.FalcataClassifier",
        "from lightgbm.sklearn import LGBMNotFittedError as E; assert E is falcata.sklearn.FalcataNotFittedError",
        "from lightgbm.dask import DaskLGBMClassifier as D; assert D is falcata.DaskFalcataClassifier",
        "import lightgbm.basic; assert lightgbm.basic.Booster is falcata.Booster",
        # Optuna's integration reads the module's __dict__ for the names in __all__
        "import lightgbm as lgb; assert all(name in lgb.__dict__ for name in lgb.__all__ if hasattr(lgb, name))",
        "del sys.modules['lightgbm'], sys.modules['falcata']; import importlib.util as u; u.find_spec('lightgbm')",
        "import lightgbm as lgb; [lgb.__dict__[n] for n in lgb.__all__ if hasattr(lgb, n)]; assert callable(falcata.ranger)",
        "import importlib.util; assert importlib.util.find_spec('lightgbm.no_such_module') is None",
    ],
)
def test_falcata_stands_in_for_lightgbm(code):
    script = f"import sys, falcata; sys.modules['lightgbm'] = falcata; {code}"
    subprocess.run([sys.executable, "-c", script], check=True, timeout=120)


def test_falcata_module_can_be_pickled():
    assert pickle.loads(pickle.dumps(flc)) is flc
    cloudpickle = pytest.importorskip("cloudpickle")
    assert cloudpickle.loads(cloudpickle.dumps(lambda: flc.__version__))() == flc.__version__


def test_to_lightgbm_needs_the_real_package(rng_fixed_seed, monkeypatch):
    X = rng_fixed_seed.normal(size=(100, 2))
    booster = flc.train({"objective": "regression", "verbose": -1}, flc.Dataset(X, label=X[:, 0]), 1)
    monkeypatch.setitem(sys.modules, "lightgbm", flc)
    with pytest.raises(ImportError, match="real lightgbm"):
        booster.to_lightgbm()


OLD_MODEL = Path(__file__).absolute().parents[1] / "data" / "lightgbm_2_1_2_model.txt"


@pytest.mark.parametrize("trailer", ["", "\npandas_categorical:null\n"])
@pytest.mark.parametrize("has_parameters", [True, False])
def test_a_model_file_of_lightgbm_2_1_loads(has_parameters, trailer):
    """The file, written by LightGBM 2.1.2, has no "end of trees" and no "end of parameters". 2.1.0 wrote no parameters."""
    text = OLD_MODEL.read_text()
    if not has_parameters:
        text = text[: text.index("parameters:")]
    X = np.random.RandomState(0).randn(500, 4)
    X[::7, 1] = np.nan
    # predictions of LightGBM 2.1.2
    want = [1.2354032952745968, 1.2354032952745968, 0.6907019107665127, 0.9251611636721928, 1.2354032952745968]
    np.testing.assert_allclose(flc.Booster(model_str=text + trailer).predict(X[:5]), want, rtol=1e-12)

    no_trees = text[: text.index("tree_sizes=")] + "tree_sizes=\n\n\n" + text[text.index("feature importances:") :]
    assert flc.Booster(model_str=no_trees + trailer).num_trees() == 0


def test_an_old_model_file_that_was_cut_off_is_refused():
    text = OLD_MODEL.read_text()
    text = text[: text.index("feature importances:")]
    for cut in ("", "end of tr"):
        with pytest.raises(flc.basic.FalcataError, match="end of trees"):
            flc.Booster(model_str=text + cut)
