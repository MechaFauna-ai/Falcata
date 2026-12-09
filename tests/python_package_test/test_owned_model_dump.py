# coding: utf-8
"""Tests for owned-buffer model serialization and single-tree JSON dump."""

import ctypes
import json
import shutil
import sys
import types

import numpy as np
import pandas as pd
import pytest

import falcata as lgb
from falcata import basic, plotting


def _legacy_model_to_string(
    booster: lgb.Booster,
    num_iteration=None,
    start_iteration: int = 0,
    importance_type: str = "split",
) -> str:
    """Reference implementation using the legacy two-call FLC_BoosterSaveModelToString C API."""
    if num_iteration is None:
        num_iteration = booster.best_iteration
    importance_type_int = basic._FEATURE_IMPORTANCE_TYPE_MAPPER[importance_type]
    buffer_len = 1 << 20
    tmp_out_len = ctypes.c_int64(0)
    string_buffer = ctypes.create_string_buffer(buffer_len)
    ptr = ctypes.c_char_p(ctypes.addressof(string_buffer))
    basic._safe_call(
        basic._LIB.FLC_BoosterSaveModelToString(
            booster._handle,
            ctypes.c_int(start_iteration),
            ctypes.c_int(num_iteration),
            ctypes.c_int(importance_type_int),
            ctypes.c_int64(buffer_len),
            ctypes.byref(tmp_out_len),
            ptr,
        )
    )
    actual_len = tmp_out_len.value
    if actual_len > buffer_len:
        string_buffer = ctypes.create_string_buffer(actual_len)
        ptr = ctypes.c_char_p(ctypes.addressof(string_buffer))
        basic._safe_call(
            basic._LIB.FLC_BoosterSaveModelToString(
                booster._handle,
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                ctypes.c_int(importance_type_int),
                ctypes.c_int64(actual_len),
                ctypes.byref(tmp_out_len),
                ptr,
            )
        )
    ret = string_buffer.value.decode("utf-8")
    ret += basic._dump_pandas_categorical(booster.pandas_categorical)
    return ret


def _legacy_dump_model(
    booster: lgb.Booster,
    num_iteration=None,
    start_iteration: int = 0,
    importance_type: str = "split",
    object_hook=None,
):
    """Reference implementation using the legacy two-call FLC_BoosterDumpModel C API."""
    if num_iteration is None:
        num_iteration = booster.best_iteration
    importance_type_int = basic._FEATURE_IMPORTANCE_TYPE_MAPPER[importance_type]
    buffer_len = 1 << 20
    tmp_out_len = ctypes.c_int64(0)
    string_buffer = ctypes.create_string_buffer(buffer_len)
    ptr = ctypes.c_char_p(ctypes.addressof(string_buffer))
    basic._safe_call(
        basic._LIB.FLC_BoosterDumpModel(
            booster._handle,
            ctypes.c_int(start_iteration),
            ctypes.c_int(num_iteration),
            ctypes.c_int(importance_type_int),
            ctypes.c_int64(buffer_len),
            ctypes.byref(tmp_out_len),
            ptr,
        )
    )
    actual_len = tmp_out_len.value
    if actual_len > buffer_len:
        string_buffer = ctypes.create_string_buffer(actual_len)
        ptr = ctypes.c_char_p(ctypes.addressof(string_buffer))
        basic._safe_call(
            basic._LIB.FLC_BoosterDumpModel(
                booster._handle,
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                ctypes.c_int(importance_type_int),
                ctypes.c_int64(actual_len),
                ctypes.byref(tmp_out_len),
                ptr,
            )
        )
    ret = json.loads(string_buffer.value.decode("utf-8"), object_hook=object_hook)
    ret["pandas_categorical"] = json.loads(
        json.dumps(
            booster.pandas_categorical,
            default=basic._json_default_with_numpy,
        )
    )
    return ret


def _legacy_create_tree_digraph(
    booster,
    tree_index=0,
    show_info=None,
    precision=3,
    orientation="horizontal",
    example_case=None,
    max_category_values=10,
    **kwargs,
):
    """Reference digraph builder using full dump_model()."""
    if isinstance(booster, lgb.FalcataModel):
        booster = booster.booster_
    model = booster.dump_model()
    tree_infos = model["tree_info"]
    feature_names = model.get("feature_names", None)
    monotone_constraints = model.get("monotone_constraints", None)
    tree_info = tree_infos[tree_index]
    if show_info is None:
        show_info = []
    if example_case is not None:
        if isinstance(example_case, pd.DataFrame):
            example_case = basic._data_from_pandas(
                data=example_case,
                feature_name="auto",
                categorical_feature="auto",
                pandas_categorical=booster.pandas_categorical,
            )[0]
        example_case = example_case[0]
    return plotting._to_graphviz(
        tree_info=tree_info,
        show_info=show_info,
        feature_names=feature_names,
        precision=precision,
        orientation=orientation,
        constraints=monotone_constraints,
        example_case=example_case,
        max_category_values=max_category_values,
        **kwargs,
    )


@pytest.fixture(scope="module")
def small_and_large_boosters():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(600, 12)).astype(np.float32)
    y = (X[:, 0] * 1.5 - X[:, 1] + 0.5 * X[:, 2] * X[:, 3] + rng.normal(scale=0.3, size=600)).astype(np.float32)
    ds = lgb.Dataset(X, label=y)
    params = {
        "objective": "regression",
        "num_leaves": 31,
        "min_data_in_leaf": 5,
        "learning_rate": 0.05,
        "verbosity": -1,
        "num_threads": 2,
        "deterministic": True,
        "seed": 42,
    }
    small_bst = lgb.train(params, ds, num_boost_round=10)
    # 700 trees with num_leaves=31 yields >1.5 MiB text and >5 MiB JSON.
    large_bst = lgb.train(params, ds, num_boost_round=700)
    return small_bst, large_bst, X


def test_model_to_string_small_and_large_exact_parity(small_and_large_boosters):
    small_bst, large_bst, X = small_and_large_boosters

    for bst in (small_bst, large_bst):
        for imp_type in ("split", "gain"):
            owned = bst.model_to_string(importance_type=imp_type)
            legacy = _legacy_model_to_string(bst, importance_type=imp_type)
            assert owned == legacy

    # Verify the large model actually exercises the >1 MiB path.
    large_str = large_bst.model_to_string()
    assert len(large_str.encode("utf-8")) > (1 << 20)

    # Round-trip predictions remain identical.
    reloaded = lgb.Booster(model_str=large_str)
    np.testing.assert_allclose(reloaded.predict(X[:50]), large_bst.predict(X[:50]), rtol=1e-12, atol=1e-12)

    # Iteration slicing parity.
    for start_iter, num_iter in [(0, 5), (2, 4), (5, -1), (0, 0), (100, 5)]:
        assert small_bst.model_to_string(
            num_iteration=num_iter, start_iteration=start_iter, importance_type="gain"
        ) == _legacy_model_to_string(
            small_bst, num_iteration=num_iter, start_iteration=start_iter, importance_type="gain"
        )


def test_dump_model_small_and_large_exact_parity(small_and_large_boosters):
    small_bst, large_bst, _ = small_and_large_boosters

    for bst in (small_bst, large_bst):
        for imp_type in ("split", "gain"):
            assert bst.dump_model(importance_type=imp_type) == _legacy_dump_model(bst, importance_type=imp_type)

    # Verify large dump exceeds 1 MiB.
    assert len(json.dumps(large_bst.dump_model()).encode("utf-8")) > (1 << 20)

    # Test object_hook parity.
    seen_owned = []
    seen_legacy = []

    def hook_owned(d):
        if "leaf_index" in d:
            seen_owned.append(d["leaf_index"])
        return d

    def hook_legacy(d):
        if "leaf_index" in d:
            seen_legacy.append(d["leaf_index"])
        return d

    d_owned = small_bst.dump_model(start_iteration=2, num_iteration=5, importance_type="gain", object_hook=hook_owned)
    d_legacy = _legacy_dump_model(
        small_bst, start_iteration=2, num_iteration=5, importance_type="gain", object_hook=hook_legacy
    )
    assert d_owned == d_legacy
    assert seen_owned == seen_legacy
    assert len(seen_owned) > 0


def test_dump_single_tree_exact_parity_and_errors(small_and_large_boosters):
    small_bst, large_bst, _ = small_and_large_boosters

    full_small = small_bst.dump_model()
    shared_keys = (
        "name",
        "version",
        "num_class",
        "num_tree_per_iteration",
        "label_index",
        "max_feature_idx",
        "objective",
        "average_output",
        "feature_names",
        "monotone_constraints",
        "pandas_categorical",
    )
    for idx in (0, 3, 9):
        single = small_bst._dump_single_tree(idx)
        for key in shared_keys:
            assert single[key] == full_small[key]
        assert single["tree_info"] == [full_small["tree_info"][idx]]

    # object_hook on _dump_single_tree.
    leaves = []

    def hook(d):
        if "leaf_index" in d:
            leaves.append(d["leaf_index"])
        return d

    single_hooked = small_bst._dump_single_tree(0, object_hook=hook)
    assert single_hooked["tree_info"] == [full_small["tree_info"][0]]
    assert len(leaves) == full_small["tree_info"][0]["num_leaves"]

    # Large forest middle tree.
    full_large = large_bst.dump_model()
    single_mid = large_bst._dump_single_tree(350)
    assert single_mid["tree_info"] == [full_large["tree_info"][350]]

    # Out-of-range / negative / overflow indices raise FalcataError.
    for bad_idx in (-1, 10, 100, 10**20, -(10**20)):
        with pytest.raises(basic.FalcataError, match="out of range"):
            small_bst._dump_single_tree(bad_idx)


def _ensure_graphviz(monkeypatch):
    """Return real graphviz if installed, otherwise install a recording Digraph stub."""
    try:
        import graphviz  # noqa: PLC0415

        return graphviz
    except ImportError:
        pass

    class _RecordingDigraph:
        def __init__(self, **kwargs):
            self.kwargs = dict(kwargs)
            self.attrs = []
            self.nodes = []
            self.edges = []

        def attr(self, *args, **kwargs):
            self.attrs.append((args, dict(kwargs)))

        def node(self, name, **kwargs):
            self.nodes.append((name, dict(kwargs)))

        def edge(self, parent, child, label=None, **kwargs):
            self.edges.append((parent, child, label, dict(kwargs)))

        @property
        def source(self) -> str:
            return json.dumps(
                {
                    "kwargs": self.kwargs,
                    "attrs": self.attrs,
                    "nodes": self.nodes,
                    "edges": self.edges,
                },
                sort_keys=True,
            )

    fake_mod = types.ModuleType("graphviz")
    fake_mod.Digraph = _RecordingDigraph  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "graphviz", fake_mod)
    return fake_mod


def test_create_tree_digraph_exact_parity_across_models(monkeypatch):
    _ensure_graphviz(monkeypatch)
    rng = np.random.default_rng(7)

    # 1. Binary classification with monotone constraints & many trees.
    X_bin = rng.normal(size=(300, 6)).astype(np.float32)
    y_bin = (X_bin[:, 0] - X_bin[:, 1] + rng.normal(scale=0.5, size=300) > 0).astype(np.int32)
    bst_bin = lgb.train(
        {
            "objective": "binary",
            "num_leaves": 15,
            "monotone_constraints": [1, -1, 0, 0, 1, -1],
            "verbosity": -1,
            "num_threads": 2,
            "seed": 7,
        },
        lgb.Dataset(X_bin, label=y_bin),
        num_boost_round=60,
    )
    all_show_info = [
        "split_gain",
        "internal_value",
        "internal_weight",
        "internal_count",
        "leaf_weight",
        "leaf_count",
        "data_percentage",
    ]
    for tree_idx in (0, 29, 59, -1, -5, np.int64(12)):
        for precision in (2, 5, None):
            actual = lgb.create_tree_digraph(
                bst_bin,
                tree_index=tree_idx,
                show_info=all_show_info,
                precision=precision,
                orientation="vertical",
                example_case=X_bin[[0]],
            )
            expected = _legacy_create_tree_digraph(
                bst_bin,
                tree_index=tree_idx,
                show_info=all_show_info,
                precision=precision,
                orientation="vertical",
                example_case=X_bin[[0]],
            )
            assert actual.source == expected.source

    # Out-of-range & invalid tree_index errors.
    for bad_idx in (60, 100, -61, -100, 10**20, -(10**20)):
        with pytest.raises(IndexError, match="tree_index is out of range."):
            lgb.create_tree_digraph(bst_bin, tree_index=bad_idx)
    for bad_type in (1.5, "0"):
        with pytest.raises(TypeError, match="cannot be interpreted as an integer"):
            lgb.create_tree_digraph(bst_bin, tree_index=bad_type)

    # 2. Multiclass classification.
    y_mc = rng.integers(0, 3, size=300)
    bst_mc = lgb.train(
        {
            "objective": "multiclass",
            "num_class": 3,
            "num_leaves": 7,
            "verbosity": -1,
            "num_threads": 2,
            "seed": 7,
        },
        lgb.Dataset(X_bin, label=y_mc),
        num_boost_round=15,
    )
    assert bst_mc.num_trees() == 45
    for tree_idx in (0, 1, 2, 22, 44, -1):
        assert (
            lgb.create_tree_digraph(bst_mc, tree_index=tree_idx, show_info=["split_gain", "leaf_count"]).source
            == _legacy_create_tree_digraph(bst_mc, tree_index=tree_idx, show_info=["split_gain", "leaf_count"]).source
        )

    # 3. Categorical features with pandas_categorical & example_case DataFrame.
    df = pd.DataFrame(
        {
            "num": rng.normal(size=200),
            "cat": pd.Categorical(rng.choice(["a", "b", "c", "d", "e", "f", "g"], size=200)),
        }
    )
    y_cat = (df["num"].to_numpy() + df["cat"].cat.codes.to_numpy() * 0.8 + rng.normal(scale=0.2, size=200)).astype(
        np.float32
    )
    bst_cat = lgb.train(
        {
            "objective": "regression",
            "num_leaves": 7,
            "min_data_in_leaf": 5,
            "min_data_per_group": 2,
            "verbosity": -1,
            "num_threads": 1,
            "seed": 7,
        },
        lgb.Dataset(df, label=y_cat),
        num_boost_round=12,
    )
    assert bst_cat.pandas_categorical is not None
    # Also verify model_to_string & dump_model preserve pandas_categorical identically.
    assert bst_cat.model_to_string() == _legacy_model_to_string(bst_cat)
    assert bst_cat.dump_model() == _legacy_dump_model(bst_cat)
    for tree_idx in (0, 5, -1):
        actual = lgb.create_tree_digraph(
            bst_cat,
            tree_index=tree_idx,
            show_info=["split_gain", "leaf_weight"],
            max_category_values=2,
            example_case=df.iloc[[0]],
        )
        expected = _legacy_create_tree_digraph(
            bst_cat,
            tree_index=tree_idx,
            show_info=["split_gain", "leaf_weight"],
            max_category_values=2,
            example_case=df.iloc[[0]],
        )
        assert actual.source == expected.source


def test_create_tree_digraph_respects_best_iteration(monkeypatch):
    _ensure_graphviz(monkeypatch)
    rng = np.random.default_rng(11)
    X = rng.normal(size=(200, 4)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int32)
    bst = lgb.train(
        {"objective": "binary", "num_leaves": 7, "verbosity": -1, "num_threads": 1, "seed": 11},
        lgb.Dataset(X, label=y),
        num_boost_round=10,
    )
    bst.best_iteration = 4

    # tree_index=-1 must select tree 3 (last tree of best_iteration=4), matching dump_model().
    assert lgb.create_tree_digraph(bst, tree_index=-1).source == _legacy_create_tree_digraph(bst, tree_index=-1).source
    assert lgb.create_tree_digraph(bst, tree_index=-1).source == lgb.create_tree_digraph(bst, tree_index=3).source

    # tree_index=4 is out of range for best_iteration=4.
    with pytest.raises(IndexError, match="tree_index is out of range."):
        lgb.create_tree_digraph(bst, tree_index=4)
    with pytest.raises(IndexError, match="tree_index is out of range."):
        lgb.create_tree_digraph(bst, tree_index=-5)


def test_plot_tree_smoke():
    pytest.importorskip("graphviz")
    if shutil.which("dot") is None:
        pytest.skip("the graphviz `dot` executable is not installed")
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")

    rng = np.random.default_rng(3)
    X = rng.normal(size=(150, 4)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int32)
    bst = lgb.train(
        {"objective": "binary", "num_leaves": 5, "verbosity": -1, "num_threads": 1, "seed": 3},
        lgb.Dataset(X, label=y),
        num_boost_round=8,
    )
    ax = lgb.plot_tree(bst, tree_index=4, show_info=["split_gain", "leaf_count"])
    assert isinstance(ax, mpl.axes.Axes)


@pytest.mark.parametrize("method", ["model_to_string", "dump_model", "_dump_single_tree"])
def test_owned_buffer_freed_on_copy_failure(monkeypatch, method):
    rng = np.random.default_rng(99)
    X = rng.normal(size=(100, 4)).astype(np.float32)
    y = X[:, 0] - X[:, 1]
    bst = lgb.train(
        {"objective": "regression", "num_leaves": 5, "verbosity": -1, "num_threads": 1},
        lgb.Dataset(X, label=y),
        num_boost_round=3,
    )

    real_free = basic._LIB.FLC_FreeOwnedBuffer
    freed = []

    def free_and_record(ptr):
        freed.append(ptr)
        real_free(ptr)

    monkeypatch.setattr(basic._LIB, "FLC_FreeOwnedBuffer", free_and_record)
    monkeypatch.setattr(
        basic.codecs,
        "utf_8_decode",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("copy failed")),
    )
    call = (lambda: bst._dump_single_tree(0)) if method == "_dump_single_tree" else getattr(bst, method)
    with pytest.raises(RuntimeError, match="copy failed"):
        call()
    assert len(freed) == 1
