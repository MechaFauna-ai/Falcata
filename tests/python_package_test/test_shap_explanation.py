# coding: utf-8
"""``shap_explanation()``: contributions over the caller's columns, on the scale of the model's margin."""

import importlib.util
import os
import re
import sys
import types

import numpy as np
import pytest

import falcata as flc

DEVICES = ["cpu", "cuda"] if os.environ.get("TASK") == "cuda" else ["cpu"]
needs_shap = pytest.mark.skipif(importlib.util.find_spec("shap") is None, reason="needs the shap package")


class _Explanation:
    """The fields of ``shap.Explanation`` the tests read, for environments without shap."""

    def __init__(self, values, base_values=None, data=None, display_data=None, feature_names=None, output_names=None):
        self.values, self.base_values, self.data = values, base_values, data
        self.display_data, self.feature_names, self.output_names = display_data, feature_names, output_names


@pytest.fixture(autouse=True)
def _stub_missing_shap(monkeypatch):
    if importlib.util.find_spec("shap") is None:
        stub = types.ModuleType("shap")
        stub.Explanation = _Explanation
        monkeypatch.setitem(sys.modules, "shap", stub)


def _fields(text):
    """Parse the ``name=v1 v2 ...`` lines of a pool's text form."""
    out = {}
    for line in text.splitlines():
        name, sep, value = line.partition("=")
        if sep:
            out[name] = [float(v) for v in value.split()] if re.fullmatch(r"[-+.\deinfa ]*", value) else value
    return out


def _ints(fields, name):
    return [int(v) for v in fields.get(name, [])]


def _reference_shares(booster):
    """Rebuild the (model features x input columns) shares from the model text, without the library's code."""
    text = booster.model_to_string()
    sections = {
        name: _fields(text[text.index(f"\n{name}:\n") : text.index(f"\nend of {name}")])
        for name in ("cat_ctr_pool", "feature_pool", "oblique_pool")
        if f"\n{name}:\n" in text
    }
    first = next(iter(sections.values()), None)
    if first is None:
        return np.eye(booster.num_feature())
    n_input = int(first.get("num_raw_features", first.get("num_input_features"))[0])
    shares = list(np.eye(n_input))

    def add(weights_by_column, count=1):
        total = sum(weights_by_column.values())
        row = sum(
            shares[c] * (w / total if total > 0 else 1 / len(weights_by_column)) for c, w in weights_by_column.items()
        )
        shares.extend([row] * count)

    if "cat_ctr_pool" in sections:
        ctr = sections["cat_ctr_pool"]
        per_spec = 1 + int(ctr.get("num_targets", [1])[0]) * len(ctr["priors"])
        offsets, cols = _ints(ctr, "rsfc_spec_offsets"), _ints(ctr, "rsfc_spec_cols")
        for s, (c0, c1) in enumerate(zip(_ints(ctr, "spec_col0"), _ints(ctr, "spec_col1"), strict=True)):
            columns = [c for c in (c0, c1) if c >= 0] or cols[offsets[s] : offsets[s + 1]]
            add(dict.fromkeys(columns, 1.0), per_spec)
    if "feature_pool" in sections:
        fp = sections["feature_pool"]
        for pair in zip(_ints(fp, "inter_col0"), _ints(fp, "inter_col1"), strict=True):
            add(dict.fromkeys(pair, 1.0))
        for group, num in zip(_ints(fp, "gb_cat_col"), _ints(fp, "gb_num_col"), strict=True):
            add({group: 1.0}, 2)
            add(dict.fromkeys((group, num), 1.0), 3)
        for c in _ints(fp, "freq_col"):
            add({c: 1.0})
        if _ints(fp, "row_bin_cols"):
            add(dict.fromkeys(_ints(fp, "row_bin_cols"), 1.0), 4)
        if _ints(fp, "row_num_cols"):
            add(dict.fromkeys(_ints(fp, "row_num_cols"), 1.0), 6)
        rank = int(fp.get("svd_rank", [0])[0])
        if rank:
            owner = _ints(fp, "svd_na_cols") + _ints(fp, "svd_bin_cols")
            owner = dict(enumerate(owner))
            offsets, terms = _ints(fp, "svd_cat_offsets"), _ints(fp, "svd_cat_term_ids")
            for i, c in enumerate(_ints(fp, "svd_cat_cols")):
                owner.update(dict.fromkeys(terms[offsets[i] : offsets[i + 1]], c))
            loadings = np.abs(np.asarray(fp["svd_V"]).reshape(-1, rank) * np.asarray(fp["svd_weights"])[:, None])
            for r in range(rank):
                weights = {}
                for term, c in owner.items():
                    weights[c] = weights.get(c, 0.0) + loadings[term, r]
                add(weights)
    if "oblique_pool" in sections:
        ob = sections["oblique_pool"]
        n_raw, offsets, cols = int(ob["num_raw_features"][0]), _ints(ob, "proj_offsets"), _ints(ob, "proj_cols")
        for j in range(int(ob["num_proj"][0])):
            weights = {}
            for t in range(offsets[j], offsets[j + 1]):
                weights[cols[t]] = weights.get(cols[t], 0.0) + abs(ob["proj_weights"][t])
            add(weights)
        blocks = int(ob.get("na_summary_blocks", [0])[0])
        if blocks:
            limit = int(ob.get("na_raw_limit", [n_raw])[0])
            add(dict.fromkeys(range(limit), 1.0))
            for b in range(blocks):
                block = [c for c in range(limit) if c * blocks // limit == b]
                add(dict.fromkeys(block or range(limit), 1.0))
    return np.asarray(shares)


def _data(rng, n=400):
    X = np.column_stack(
        [rng.integers(0, 6, n), rng.integers(0, 4, n), rng.integers(0, 2, n), rng.normal(size=(n, 4))]
    ).astype(np.float64)
    X[rng.random(X.shape) < 0.05] = np.nan
    margin = np.nan_to_num(X[:, 3] * X[:, 4]) + np.nan_to_num(X[:, 0] % 3) + np.nan_to_num(X[:, 5])
    return X, margin + rng.normal(scale=0.1, size=n)


def _label(margin, objective):
    if objective == "binary":
        return (margin > np.median(margin)).astype(np.float64)
    if objective == "multiclass":
        return np.digitize(margin, np.quantile(margin, [1 / 3, 2 / 3])).astype(np.float64)
    return margin


def _train(rng, objective, *, forest=False, pools=(), rounds=8):
    X, margin = _data(rng)
    y = _label(margin, objective)
    num_class = 3 if objective == "multiclass" else 1
    X_model, fitted = X, []
    if "ctr" in pools:
        pool = flc.CatCTRPool(max_order=2, max_rsfc_specs=2)
        X_model = pool.fit_transform(
            X_model, y, categorical_cols=[0, 1, 2], numeric_cols=[3, 4, 5, 6], dtype=np.float64, num_classes=num_class
        )
        fitted.append(("set_cat_ctr_pool", pool, {}))
    if "features" in pools:
        pool = flc.FeaturePool(max_freq_cols=2, enable_row_stats=True, svd_rank=3)
        X_model = pool.fit_transform(
            X_model, y, numeric_cols=[3, 4, 5, 6], categorical_cols=[0, 1, 2], dtype=np.float64, num_classes=num_class
        )
        fitted.append(("set_feature_pool", pool, {}))
    if "oblique" in pools:
        pool = flc.ObliquePool(num_projections=12, seed=int(rng.integers(100)))
        width = X_model.shape[1]
        limit = X.shape[1]
        missing = np.isnan(X_model[:, :limit])
        blocks = np.arange(limit) * 3 // limit
        counts = [missing.sum(axis=1)] + [missing[:, blocks == b].sum(axis=1) for b in range(3)]
        X_model = np.column_stack([pool.fit_transform(X_model, np.float64), *counts])
        fitted.append(
            ("set_oblique_pool", pool, {"num_raw_features": width, "na_summary_blocks": 3, "na_raw_limit": limit})
        )
    device_type = "cuda" if os.environ.get("TASK") == "cuda" else "cpu"
    params = {
        "objective": objective,
        "device_type": device_type,
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "verbose": -1,
        "num_threads": 2,
    }
    params.update(num_class=num_class, seed=int(rng.integers(100)))
    if forest:
        params.update(boosting="rf", bagging_freq=1, bagging_fraction=0.6, feature_fraction=0.8)
    booster = flc.train(params, flc.Dataset(X_model, label=y), rounds)
    for setter, pool, kwargs in reversed(fitted):
        getattr(booster, setter)(pool, **kwargs)
    return booster, X, num_class


def _check(booster, X, num_class, divisor, *, device="cpu", start=0, count=None):
    """Compare an explanation with the reference mapping of pred_contrib, and its sums with the raw score."""
    kwargs = {"start_iteration": start, "num_iteration": count, "device": device}
    explanation = booster.shap_explanation(X, **kwargs)
    shares = _reference_shares(booster)
    contrib = np.asarray(booster.predict(X, pred_contrib=True, start_iteration=start, num_iteration=count))
    contrib = contrib.reshape(len(X), num_class, -1) / divisor
    values = explanation.values if num_class > 1 else explanation.values[:, :, None]
    base = explanation.base_values if num_class > 1 else explanation.base_values[:, None]
    np.testing.assert_allclose(values, (contrib[:, :, :-1] @ shares).transpose(0, 2, 1), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(base, contrib[:, :, -1], rtol=1e-12)
    raw = np.asarray(booster.predict(X, raw_score=True, start_iteration=start, num_iteration=count))
    np.testing.assert_allclose(values.sum(axis=1) + base, raw.reshape(len(X), num_class) / divisor, atol=1e-8)
    return explanation


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pools", [(), ("ctr",), ("features",), ("oblique",), ("ctr", "features", "oblique")])
@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
def test_contributions_are_mapped_to_the_input_columns(rng_fixed_seed, objective, pools, device):
    rng = rng_fixed_seed
    booster, X, num_class = _train(rng, objective, pools=pools)
    explanation = _check(booster, X, num_class, 1, device=device)
    assert explanation.values.shape[1] == X.shape[1]
    assert list(explanation.feature_names) == booster.feature_name()[: X.shape[1]]
    np.testing.assert_array_equal(explanation.data, X)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
def test_random_forest_is_scaled_to_the_average(rng_fixed_seed, objective, device):
    rng = rng_fixed_seed
    booster, X, num_class = _train(rng, objective, forest=True, pools=("oblique",))
    _check(booster, X, num_class, 8, device=device)
    explanation = _check(booster, X, num_class, 3, device=device, start=2, count=3)
    if objective == "regression":
        averaged = booster.predict(X, start_iteration=2, num_iteration=3)
        np.testing.assert_allclose(explanation.values.sum(axis=1) + explanation.base_values, averaged, atol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_composite_contributions(rng_fixed_seed, device):
    rng = rng_fixed_seed
    first, X, _ = _train(rng, "regression", pools=("oblique",))
    second, _, _ = _train(rng, "regression", pools=("ctr",))
    additive = flc.Booster.create_composite_additive(first, second)
    hybrid = flc.Booster.create_composite_hybrid(
        primary=first, linear=second, linear_weight=-0.5, scalar_intercept=1.25, temperature=2.0
    )
    parts = [first.shap_explanation(X), second.shap_explanation(X)]
    for composite, weight, intercept, temperature in ((additive, 1.0, 0.0, 1.0), (hybrid, -0.5, 1.25, 2.0)):
        explanation = composite.shap_explanation(X, device=device)
        values = (parts[0].values + weight * parts[1].values) / temperature
        base = (parts[0].base_values + weight * parts[1].base_values + intercept) / temperature
        np.testing.assert_allclose(explanation.values, values, atol=1e-10)
        np.testing.assert_allclose(explanation.base_values, base, atol=1e-10)
        raw = composite.predict(X, raw_score=True) / temperature
        np.testing.assert_allclose(explanation.values.sum(axis=1) + explanation.base_values, raw, atol=1e-8)
        # pred_contrib itself keeps adding up to the raw score, in C and Fortran order and in single precision
        for data in (X, np.asfortranarray(X), X.astype(np.float32)):
            contrib = composite.predict(data, pred_contrib=True, device=device)
            np.testing.assert_allclose(contrib.sum(axis=1), composite.predict(data, raw_score=True), atol=1e-6)
        np.testing.assert_array_equal(contrib, composite.predict(data, pred_contrib=True, device="cpu"))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pools", [(), ("oblique",)])
def test_multiclass_composite_contributions(rng_fixed_seed, pools, device):
    sparse = pytest.importorskip("scipy.sparse")
    rng = rng_fixed_seed
    first, X, _ = _train(rng, "multiclass", pools=pools)
    second, _, _ = _train(rng, "multiclass")
    composite = flc.Booster.create_composite_additive(first, second)
    parts = [first.shap_explanation(X), second.shap_explanation(X)]
    for data in (X, sparse.csr_matrix(X), sparse.csc_matrix(X)):
        explanation = composite.shap_explanation(data, device=device)
        assert explanation.values.shape == (len(X), X.shape[1], 3)
        np.testing.assert_allclose(explanation.values, parts[0].values + parts[1].values, atol=1e-10)
        np.testing.assert_allclose(explanation.base_values, parts[0].base_values + parts[1].base_values, atol=1e-10)
        raw = composite.predict(data, raw_score=True)
        np.testing.assert_allclose(explanation.values.sum(axis=1) + explanation.base_values, raw, atol=1e-8)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pools", [("ctr",), ("features",), ("oblique",), ("ctr", "features", "oblique")])
@pytest.mark.parametrize("objective", ["regression", "multiclass"])
def test_sparse_input_with_embedded_pools(rng_fixed_seed, objective, pools, device):
    sparse = pytest.importorskip("scipy.sparse")
    booster, X, _ = _train(rng_fixed_seed, objective, pools=pools)
    dense = booster.shap_explanation(X)
    for convert in (sparse.csr_matrix, sparse.csc_matrix):
        explanation = booster.shap_explanation(convert(X), device=device)
        np.testing.assert_allclose(explanation.values, dense.values, atol=1e-10)
        np.testing.assert_allclose(explanation.base_values, dense.base_values, atol=1e-10)


def test_composites_without_exact_contributions_are_refused(rng_fixed_seed):
    rng = rng_fixed_seed
    first, X, _ = _train(rng, "regression")
    second, _, _ = _train(rng, "regression")
    clipped = flc.Booster.create_composite_additive(first, second, clip_bounds=(-1.0, 1.0))
    with pytest.raises(flc.basic.FalcataError, match="clipped submodel.*PermutationExplainer"):
        clipped.shap_explanation(X)
    logged = flc.Booster.create_composite_hybrid(primary=first, log1p_terms=[(second, 0.5, 1.0, -5.0, 5.0)])
    with pytest.raises(flc.basic.FalcataError, match="log1p-target"):
        logged.shap_explanation(X)


@pytest.mark.parametrize("params", [{"linear_tree": True}, {"split_axis": "sparse_oblique"}])
def test_trees_without_exact_contributions_are_refused(rng_fixed_seed, params):
    rng = rng_fixed_seed
    X = rng.normal(size=(500, 4))
    y = X[:, 0] + X[:, 1] * X[:, 2]
    booster = flc.train({"objective": "regression", "verbose": -1, **params}, flc.Dataset(X, label=y), 3)
    with pytest.raises(flc.basic.FalcataError, match="PermutationExplainer"):
        booster.shap_explanation(X)


def test_inputs_and_names(rng_fixed_seed):
    rng = rng_fixed_seed
    pd = pytest.importorskip("pandas")
    sparse = pytest.importorskip("scipy.sparse")
    n = 300
    df = pd.DataFrame(
        {
            "num": rng.normal(size=n),
            "cat": pd.Categorical(rng.choice(["a", "b", "c"], n)),
            "small": rng.integers(0, 9, n),
        }
    )
    y = (df["cat"] == "b") * 2.0 + df["num"] > 0.5
    model = flc.FalcataClassifier(n_estimators=5, verbose=-1).fit(df, y)
    explanation = model.shap_explanation(df)
    assert list(explanation.feature_names) == ["num", "cat", "small"]
    np.testing.assert_array_equal(explanation.data[:, 1], df["cat"].cat.codes)
    np.testing.assert_array_equal(explanation.display_data[:, 1], df["cat"].astype(object))
    np.testing.assert_allclose(
        explanation.values.sum(axis=1) + explanation.base_values, model.predict_proba(df, raw_score=True), atol=1e-9
    )

    X = rng.normal(size=(n, 5)) * (rng.random((n, 5)) < 0.4)
    labels = np.asarray(["low", "mid", "high"])[np.digitize(X[:, 0] + X[:, 1], [-0.3, 0.3])]
    model = flc.FalcataClassifier(n_estimators=5, verbose=-1).fit(sparse.csr_matrix(X), labels)
    dense = model.shap_explanation(X)
    assert dense.values.shape == (n, 5, 3)
    assert list(dense.output_names) == list(model.classes_)
    assert list(model.shap_explanation(X, output_names="abc").output_names) == ["a", "b", "c"]
    assert model.booster_.shap_explanation(X[:0]).values.shape == (0, 5, 3)
    for option in ("raw_score", "pred_early_stop", "predict_disable_shape_check"):
        with pytest.raises(TypeError, match=option):
            model.shap_explanation(X, **{option: True})
    with pytest.raises(ValueError, match="2 names, the model has 3 outputs"):
        model.shap_explanation(X, output_names="ab")
    for convert in (sparse.csr_matrix, sparse.csc_matrix):
        np.testing.assert_array_equal(model.shap_explanation(convert(X)).values, dense.values)


def test_estimator_that_stops_early_is_refused(rng_fixed_seed):
    X = rng_fixed_seed.normal(size=(300, 3))
    model = flc.FalcataClassifier(n_estimators=5, pred_early_stop=True, verbose=-1).fit(X, X[:, 0] > 0)
    with pytest.raises(flc.basic.FalcataError, match="pred_early_stop"):
        model.shap_explanation(X)
    assert model.booster_.shap_explanation(X).values.shape == X.shape
    model.set_params(pred_early_stop=False).compress("born-again")
    with pytest.raises(flc.basic.FalcataError, match="compressed model"):
        model.shap_explanation(X)


def test_arrow_nulls_are_numbers(rng_fixed_seed):
    pa = pytest.importorskip("pyarrow")
    x = rng_fixed_seed.normal(size=300)
    table = pa.table({"flag": pa.array([None if v > 1 else bool(v > 0) for v in x]), "x": x})
    booster = flc.train({"objective": "regression", "verbose": -1}, flc.Dataset(table, label=x), 3)
    explanation = booster.shap_explanation(table)
    assert explanation.feature_names == ["flag", "x"]
    np.testing.assert_array_equal(explanation.data[:, 0], np.where(x > 1, np.nan, x > 0))


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_input_is_read_as_predict_reads_it(rng_fixed_seed, device):
    rng = rng_fixed_seed
    sparse = pytest.importorskip("scipy.sparse")
    X = rng.normal(size=(400, 5)) * (rng.random((400, 5)) < 0.5)
    X[rng.random(X.shape) < 0.2] = 1e-37  # 0.0 in a dense matrix only
    y = (X[:, 0] > 0) + X[:, 1]
    booster = flc.train({"objective": "regression", "verbose": -1, "zero_as_missing": True}, flc.Dataset(X, label=y), 6)
    composite = flc.Booster.create_composite_additive(booster, booster)
    for model in (booster, composite):
        for matrix in (sparse.csr_matrix(X), sparse.csc_matrix(X)):
            explanation = model.shap_explanation(matrix, device=device)
            raw = model.predict(matrix, raw_score=True, device=device)
            np.testing.assert_allclose(explanation.values.sum(axis=1) + explanation.base_values, raw, atol=1e-9)
            contrib = model.predict(matrix, pred_contrib=True, device=device)
            np.testing.assert_array_equal(contrib.toarray(), model.predict(matrix, pred_contrib=True).toarray())
            single = model.shap_explanation(matrix.astype(np.float32), device=device)
            assert single.values.dtype == np.float64
            np.testing.assert_allclose(
                single.values.sum(axis=1) + single.base_values,
                model.predict(matrix.astype(np.float32).astype(np.float64), raw_score=True, device=device),
                atol=1e-9,
            )


def test_duplicate_sparse_entries_are_added_in_their_own_precision(rng_fixed_seed):
    sparse = pytest.importorskip("scipy.sparse")
    X = rng_fixed_seed.integers(0, 2, (200, 1)).astype(np.float32)
    booster = flc.train({"objective": "regression", "verbose": -1}, flc.Dataset(X, label=X[:, 0]), 3)
    entries = np.array([2**24, 1, -(2**24)], dtype=np.float32)
    row = sparse.csr_matrix((entries, [0, 0, 0], [0, 3]), shape=(1, 1))
    for matrix in (row, row.tocsc(), sparse.coo_matrix((entries, ([0, 0, 0], [0, 0, 0])), shape=(1, 1))):
        explanation = booster.shap_explanation(matrix)
        raw = booster.predict(matrix, raw_score=True)
        np.testing.assert_allclose(explanation.values.sum() + explanation.base_values, raw)
    dense = booster.shap_explanation(X)
    for kind in ("lil", "dok", "dia"):
        np.testing.assert_array_equal(
            booster.shap_explanation(sparse.csr_matrix(X).asformat(kind)).values, dense.values
        )


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_values_near_the_zero_threshold(rng_fixed_seed, device):
    rng = rng_fixed_seed
    sparse = pytest.importorskip("scipy.sparse")
    X = np.where(rng.random((500, 3)) < 0.5, 0.0, rng.choice([-1.0, -1e-35, -1e-36, 1e-36, 1e-35, 1.0], (500, 3)))
    booster = flc.train(
        {"objective": "regression", "verbose": -1, "min_data_in_leaf": 5}, flc.Dataset(X, label=X[:, 0] < 0), 5
    )
    composite = flc.Booster.create_composite_additive(booster, booster)
    matrix = sparse.csr_matrix(X)
    for model in (booster, composite):
        raw = model.predict(matrix, raw_score=True, device=device)
        np.testing.assert_array_equal(raw, model.predict(matrix, raw_score=True))
        explanation = model.shap_explanation(matrix, device=device)
        np.testing.assert_allclose(explanation.values.sum(axis=1) + explanation.base_values, raw, atol=1e-9)


def test_best_iteration_is_used(rng_fixed_seed):
    rng = rng_fixed_seed
    booster, X, _ = _train(rng, "regression")
    booster.best_iteration = 3
    np.testing.assert_array_equal(
        booster.shap_explanation(X).values, booster.predict(X, pred_contrib=True, num_iteration=3)[:, :-1]
    )


def test_missing_shap_is_reported(rng_fixed_seed, monkeypatch):
    rng = rng_fixed_seed
    booster, X, _ = _train(rng, "regression", rounds=1)
    monkeypatch.setitem(sys.modules, "shap", None)
    with pytest.raises(ImportError, match="install shap"):
        booster.shap_explanation(X)


def test_diverse_ensemble(rng_fixed_seed):
    rng = rng_fixed_seed
    pd = pytest.importorskip("pandas")
    X, margin = _data(rng, 600)
    df = pd.DataFrame(X, columns=list("abcdefg"))
    start = pd.Timestamp("2024-01-01")
    days = rng.integers(0, 700, len(df))
    df["when"] = [(start + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in days]
    df["then"] = [(start + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in rng.integers(0, 700, len(df))]
    y = (margin + days / 300 > np.median(margin + days / 300)).astype(int)
    ensemble = flc.DiverseEnsemble(
        task="binary", base_params={"verbosity": -1, "num_threads": 2}, preset="fast", num_boost_round=15, nfold=2
    )
    ensemble.fit(df, y)
    assert ensemble.datetime_cols_parsed_ == ["when", "then"]
    explanation = ensemble.shap_explanation(df)
    assert list(explanation.feature_names) == list(df.columns)
    assert explanation.values.shape == df.shape
    total = explanation.values.sum(axis=1) + explanation.base_values
    np.testing.assert_allclose(total, ensemble.predict(df, raw_score=True), atol=1e-7)
    when = df.columns.get_loc("when")
    assert np.abs(explanation.values[:, when]).max() > 0
    # numbers for the plots, the original values for their labels
    assert explanation.data.dtype == np.float64
    np.testing.assert_array_equal(explanation.data[:, when] - explanation.data[0, when], days - days[0])
    np.testing.assert_array_equal(explanation.data[:, 0], df["a"].astype(np.float32))
    assert list(explanation.display_data[:, when]) == list(df["when"])
    ensemble.compressed_model_ = ensemble.to_booster()
    with pytest.raises(flc.basic.FalcataError, match="compressed model"):
        ensemble.shap_explanation(df)


def test_datetime_columns_with_ambiguous_names(rng_fixed_seed):
    rng = rng_fixed_seed
    pd = pytest.importorskip("pandas")
    start = pd.Timestamp("2024-01-01")
    dates = {c: [start + pd.Timedelta(days=int(d)) for d in rng.integers(0, 700, 500)] for c in ("a", "b_c")}
    df = pd.DataFrame({c: [d.strftime("%Y-%m-%d") for d in v] for c, v in dates.items()})
    df["a_b"], df["c"] = 0.0, 0.0  # "a_b" and "c" would also make the name __dt_diff_a_b_c
    days = np.array([(dates["a"][i] - dates["b_c"][i]).days for i in range(len(df))])
    ensemble = flc.DiverseEnsemble(
        task="binary", base_params={"verbosity": -1, "num_threads": 2}, preset="fast", num_boost_round=10, nfold=2
    )
    explanation = ensemble.fit(df, (days > 0).astype(int)).shap_explanation(df[["c", "a", "b_c", "a_b"]])
    assert list(explanation.feature_names) == ["c", "a", "b_c", "a_b"]
    size = np.abs(explanation.values).max(axis=0)
    np.testing.assert_array_equal(size > 0, [False, True, True, False])


@needs_shap
@pytest.mark.parametrize("objective", ["binary", "multiclass"])
def test_shap_plots_accept_the_explanation(rng_fixed_seed, objective):
    rng = rng_fixed_seed
    import shap  # noqa: PLC0415

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    booster, X, num_class = _train(rng, objective, pools=("oblique",))
    explanation = booster.shap_explanation(X[:60])
    if num_class > 1:
        explanation = booster.shap_explanation(X[:60], output_names=["low", "mid", "high"])
    one_output = explanation[:, :, "mid"] if num_class > 1 else explanation
    assert one_output.values.shape == (60, X.shape[1])
    for plot, argument in (
        (shap.plots.beeswarm, one_output),
        (shap.plots.bar, one_output),
        (shap.plots.waterfall, one_output[0]),
        (shap.plots.scatter, one_output[:, 3]),
        (shap.plots.heatmap, one_output),
    ):
        plot(argument, show=False)
        plt.close("all")


@needs_shap
def test_permutation_explainer_covers_the_refused_models(rng_fixed_seed):
    import shap  # noqa: PLC0415

    rng = rng_fixed_seed
    X = rng.normal(size=(300, 4))
    model = flc.FalcataRegressor(n_estimators=5, linear_tree=True, verbose=-1).fit(X, X[:, 0] + X[:, 1] * X[:, 2])
    explanation = shap.PermutationExplainer(model.predict, X[:50])(X[50:60])
    np.testing.assert_allclose(explanation.values.sum(axis=1) + explanation.base_values, model.predict(X[50:60]))


@pytest.mark.skipif("cuda" not in DEVICES, reason="requires TASK=cuda")
@pytest.mark.parametrize("pools", [(), ("ctr",), ("features",), ("oblique",), ("ctr", "features", "oblique")])
@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("forest", [False, True])
def test_cuda_gpu_fold_matches_cpu_bit_exact_across_layouts_and_formats(rng_fixed_seed, objective, pools, forest):
    sparse = pytest.importorskip("scipy.sparse")
    booster, X, _ = _train(rng_fixed_seed, objective, forest=forest, pools=pools, rounds=6)
    cpu_f64 = booster.shap_explanation(X, device="cpu")
    cpu_f32 = booster.shap_explanation(X.astype(np.float32), device="cpu")

    for det in (False, True):
        gpu_c64 = booster.shap_explanation(X, device="cuda", deterministic=det)
        np.testing.assert_array_equal(gpu_c64.values, cpu_f64.values)
        np.testing.assert_array_equal(gpu_c64.base_values, cpu_f64.base_values)

    gpu_f64 = booster.shap_explanation(np.asfortranarray(X), device="cuda")
    np.testing.assert_array_equal(gpu_f64.values, cpu_f64.values)
    np.testing.assert_array_equal(gpu_f64.base_values, cpu_f64.base_values)

    gpu_c32 = booster.shap_explanation(X.astype(np.float32), device="cuda")
    np.testing.assert_array_equal(gpu_c32.values, cpu_f32.values)
    np.testing.assert_array_equal(gpu_c32.base_values, cpu_f32.base_values)

    # Sparse CSR & CSC (exact parity against CPU sparse)
    for convert in (sparse.csr_matrix, sparse.csc_matrix):
        sp = convert(X)
        cpu_sp = booster.shap_explanation(sp, device="cpu")
        gpu_sp = booster.shap_explanation(sp, device="cuda")
        np.testing.assert_array_equal(gpu_sp.values, cpu_sp.values)
        np.testing.assert_array_equal(gpu_sp.base_values, cpu_sp.base_values)

    # Arrow table (when pyarrow is installed)
    if importlib.util.find_spec("pyarrow") is not None:
        import pyarrow as pa  # noqa: PLC0415

        table = pa.table({f"c{i}": X[:, i] for i in range(X.shape[1])})
        cpu_arrow = booster.shap_explanation(table, device="cpu")
        gpu_arrow = booster.shap_explanation(table, device="cuda")
        np.testing.assert_array_equal(gpu_arrow.values, cpu_arrow.values)
        np.testing.assert_array_equal(gpu_arrow.base_values, cpu_arrow.base_values)


@pytest.mark.skipif("cuda" not in DEVICES, reason="requires TASK=cuda")
def test_cuda_gpu_fold_device_array_sklearn_and_diverse_ensemble(rng_fixed_seed):
    pd = pytest.importorskip("pandas")
    rng = rng_fixed_seed
    booster, X, _ = _train(rng, "regression", pools=("oblique",), rounds=6)
    cpu = booster.shap_explanation(X, device="cpu")

    # Zero-copy GPU tensor input -> host folded Explanation (when torch+CUDA is available)
    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is not None:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            X_gpu = torch.as_tensor(X, device="cuda", dtype=torch.float64)
            gpu_from_dev = booster.shap_explanation(X_gpu)
            np.testing.assert_array_equal(gpu_from_dev.values, cpu.values)
            np.testing.assert_array_equal(gpu_from_dev.base_values, cpu.base_values)
            assert isinstance(gpu_from_dev.values, np.ndarray)

    # Sklearn FalcataClassifier on CUDA with pandas categorical DataFrame
    n = 250
    df = pd.DataFrame(
        {
            "num": rng.normal(size=n),
            "cat": pd.Categorical(rng.choice(["a", "b", "c"], n)),
            "small": rng.integers(0, 7, n).astype(np.float64),
        }
    )
    y = ((df["cat"] == "b") * 2.0 + df["num"] > 0.3).astype(int)
    clf = flc.FalcataClassifier(n_estimators=6, device_type="cuda", verbose=-1).fit(df, y)
    cpu_clf = clf.shap_explanation(df, device="cpu")
    gpu_clf = clf.shap_explanation(df, device="cuda")
    np.testing.assert_array_equal(gpu_clf.values, cpu_clf.values)
    np.testing.assert_array_equal(gpu_clf.base_values, cpu_clf.base_values)

    # DiverseEnsemble with parsed datetimes (exercises column_sources / derived_from on CUDA)
    X_de, margin = _data(rng, 400)
    df_de = pd.DataFrame(X_de, columns=list("abcdefg"))
    start = pd.Timestamp("2024-01-01")
    days = rng.integers(0, 500, len(df_de))
    df_de["when"] = [(start + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in days]
    y_de = (margin + days / 250 > np.median(margin + days / 250)).astype(int)
    ens = flc.DiverseEnsemble(
        task="binary", base_params={"verbosity": -1, "num_threads": 2}, preset="fast", num_boost_round=10, nfold=2
    )
    ens.fit(df_de, y_de)
    cpu_ens = ens.shap_explanation(df_de, device="cpu")
    gpu_ens = ens.shap_explanation(df_de, device="cuda")
    np.testing.assert_array_equal(gpu_ens.values, cpu_ens.values)
    np.testing.assert_array_equal(gpu_ens.base_values, cpu_ens.base_values)


@pytest.mark.skipif("cuda" not in DEVICES, reason="requires TASK=cuda")
def test_cuda_gpu_fold_multi_chunk_parity_subprocess():
    import subprocess  # noqa: PLC0415

    code = """
import sys, types, numpy as np, scipy.sparse as sp, falcata as flc
stub = types.ModuleType("shap")
class _E:
    def __init__(self, values, base_values=None, **kw):
        self.values, self.base_values = values, base_values
stub.Explanation = _E
sys.modules["shap"] = stub

rng = np.random.default_rng(7)
X = rng.normal(size=(215, 8)).astype(np.float64)
ob = flc.ObliquePool(num_projections=24, seed=11)
X_aug = ob.fit_transform(X, np.float64)
y = X[:, 0] * X[:, 1] - X[:, 2]
b = flc.train({"objective": "regression", "num_leaves": 15, "min_data_in_leaf": 5, "verbose": -1}, flc.Dataset(X_aug, label=y), 6)
b.set_oblique_pool(ob, num_raw_features=8)

called = []
orig = flc.Booster._predict_contrib_to_input_cuda
def spy(self, *args, **kwargs):
    res = orig(self, *args, **kwargs)
    called.append(res is not None)
    return res
flc.Booster._predict_contrib_to_input_cuda = spy

for inp in (X, sp.csr_matrix(X), sp.csc_matrix(X)):
    cpu = b.shap_explanation(inp, device="cpu")
    gpu = b.shap_explanation(inp, device="cuda")
    assert b.cuda_predict_stats["num_chunks"] > 1, b.cuda_predict_stats
    np.testing.assert_array_equal(gpu.values, cpu.values)
    np.testing.assert_array_equal(gpu.base_values, cpu.base_values)
assert called.count(True) == 3, called

# Composite with temperature != 1.0 under multi-chunking
b2 = flc.train({"objective": "regression", "num_leaves": 10, "min_data_in_leaf": 5, "verbose": -1}, flc.Dataset(X, label=y), 4)
hyb = flc.Booster.create_composite_hybrid(primary=b, linear=b2, linear_weight=0.5, scalar_intercept=0.75, temperature=2.0)
cpu_h = hyb.shap_explanation(X, device="cpu")
gpu_h = hyb.shap_explanation(X, device="cuda")
assert hyb.cuda_predict_stats["num_chunks"] > 1, hyb.cuda_predict_stats
np.testing.assert_array_equal(gpu_h.values, cpu_h.values)
np.testing.assert_array_equal(gpu_h.base_values, cpu_h.base_values)
"""
    env = dict(os.environ)
    env["FALCATA_DEBUG"] = "predict_chunk_rows=37"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_shap_explanation_dispatch_edge_cases(rng_fixed_seed, monkeypatch):
    pd = pytest.importorskip("pandas")
    rng = rng_fixed_seed
    X = rng.normal(size=(120, 4))
    y = X[:, 0] - 0.5 * X[:, 1]

    # DataFrame column literally named "__cuda_array_interface__" must stay a host DataFrame
    df = pd.DataFrame(X, columns=["a", "__cuda_array_interface__", "c", "d"])
    booster = flc.train({"objective": "regression", "verbose": -1}, flc.Dataset(df, label=y), 4)
    exp_cpu = booster.shap_explanation(df, device="cpu")
    assert exp_cpu.values.shape == df.shape

    # Sklearn estimator with random_state Generator must not double-draw RNG on CPU
    gen1 = np.random.default_rng(12345)
    reg1 = flc.FalcataRegressor(n_estimators=4, random_state=gen1, verbose=-1).fit(X, y)
    state_before = gen1.bit_generator.state
    reg1.shap_explanation(X, device="cpu")
    after_shap = gen1.random()

    gen2 = np.random.default_rng(12345)
    reg2 = flc.FalcataRegressor(n_estimators=4, random_state=gen2, verbose=-1).fit(X, y)
    gen2.bit_generator.state = state_before
    reg2.predict(X, pred_contrib=True, device="cpu")
    after_pred = gen2.random()
    assert after_shap == after_pred

    if "cuda" in DEVICES:
        # Spy proves GPU-folded path runs and rejects use_fil & mismatched width
        called = []
        orig = flc.Booster._predict_contrib_to_input_cuda

        def _spy(self, *args, **kwargs):
            res = orig(self, *args, **kwargs)
            called.append(res is not None)
            return res

        monkeypatch.setattr(flc.Booster, "_predict_contrib_to_input_cuda", _spy)
        exp_gpu = booster.shap_explanation(df, device="cuda")
        assert called == [True]
        np.testing.assert_array_equal(exp_gpu.values, exp_cpu.values)
        np.testing.assert_array_equal(exp_gpu.base_values, exp_cpu.base_values)

        with pytest.raises(TypeError, match="use_fil"):
            booster.shap_explanation(X, device="cuda", use_fil=True)

        reg_nocheck = flc.FalcataRegressor(n_estimators=4, predict_disable_shape_check=True, verbose=-1).fit(X, y)
        short_df = pd.DataFrame(X[:, :3], columns=["a", "b", "c"])
        with pytest.raises(ValueError, match="cannot reshape"):
            reg_nocheck.shap_explanation(short_df, device="cuda")
