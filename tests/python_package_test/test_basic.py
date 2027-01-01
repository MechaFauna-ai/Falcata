# coding: utf-8
import ctypes
import filecmp
import numbers
import pickle
import re
import subprocess
import sys
import warnings
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from sklearn.datasets import dump_svmlight_file, load_svmlight_file, make_blobs
from sklearn.model_selection import train_test_split

import falcata as lgb

from .utils import BuildInfo, dummy_obj, load_breast_cancer, mse_obj, np_assert_array_equal


def test_basic(tmp_path):
    X_train, X_test, y_train, y_test = train_test_split(
        *load_breast_cancer(return_X_y=True), test_size=0.1, random_state=2
    )
    feature_names = [f"Column_{i}" for i in range(X_train.shape[1])]
    feature_names[1] = "a" * 1000  # set one name to a value longer than default buffer size
    train_data = lgb.Dataset(X_train, label=y_train, feature_name=feature_names)
    valid_data = train_data.create_valid(X_test, label=y_test)

    params = {
        "objective": "binary",
        "metric": "auc",
        "min_data": 10,
        "num_leaves": 15,
        "verbose": -1,
        "num_threads": 1,
        "max_bin": 255,
        "gpu_use_dp": True,
    }
    bst = lgb.Booster(params, train_data)
    bst.add_valid(valid_data, "valid_1")

    for i in range(20):
        bst.update()
        if i % 10 == 0:
            print(bst.eval_train(), bst.eval_valid())

    assert train_data.get_feature_name() == feature_names

    assert bst.current_iteration() == 20
    assert bst.num_trees() == 20
    assert bst.num_model_per_iteration() == 1
    if not BuildInfo.has_cuda:
        # CPU-derived reference bounds under round-once split count estimation (matching non-quantized CUDA)
        assert bst.lower_bound() == pytest.approx(-2.9365080450975101)
        assert bst.upper_bound() == pytest.approx(3.3263967622856772)

    tname = tmp_path / "svm_light.dat"
    model_file = tmp_path / "model.txt"

    bst.save_model(model_file)
    pred_from_matr = bst.predict(X_test)
    with open(tname, "w+b") as f:
        dump_svmlight_file(X_test, y_test, f)
    pred_from_file = bst.predict(tname)
    np.testing.assert_allclose(pred_from_matr, pred_from_file)

    # check saved model persistence
    bst = lgb.Booster(params, model_file=model_file)
    assert bst.feature_name() == feature_names
    pred_from_model_file = bst.predict(X_test)
    # we need to check the consistency of model file here, so test for exact equal
    np_assert_array_equal(pred_from_matr, pred_from_model_file, strict=True)

    # check early stopping is working. Make it stop very early, so the scores should be very close to zero
    pred_parameter = {"pred_early_stop": True, "pred_early_stop_freq": 5, "pred_early_stop_margin": 1.5}
    pred_early_stopping = bst.predict(X_test, **pred_parameter)
    # scores likely to be different, but prediction should still be the same
    np_assert_array_equal(np.sign(pred_from_matr), np.sign(pred_early_stopping), strict=True)

    # test that shape is checked during prediction
    bad_X_test = X_test[:, 1:]
    bad_shape_error_msg = "The number of features in data*"
    np.testing.assert_raises_regex(lgb.basic.FalcataError, bad_shape_error_msg, bst.predict, bad_X_test)
    np.testing.assert_raises_regex(
        lgb.basic.FalcataError, bad_shape_error_msg, bst.predict, sparse.csr_matrix(bad_X_test)
    )
    np.testing.assert_raises_regex(
        lgb.basic.FalcataError, bad_shape_error_msg, bst.predict, sparse.csc_matrix(bad_X_test)
    )
    with open(tname, "w+b") as f:
        dump_svmlight_file(bad_X_test, y_test, f)
    np.testing.assert_raises_regex(lgb.basic.FalcataError, bad_shape_error_msg, bst.predict, tname)
    with open(tname, "w+b") as f:
        dump_svmlight_file(X_test, y_test, f, zero_based=False)
    np.testing.assert_raises_regex(lgb.basic.FalcataError, bad_shape_error_msg, bst.predict, tname)


def test_booster_rollback_one_iter(rng):
    """Test that Booster.rollback_one_iter() correctly rolls back one boosting iteration."""
    X = rng.uniform(size=(100, 5))
    y = rng.integers(0, 2, size=(100,))
    X_test = rng.uniform(size=(10, 5))

    train_data = lgb.Dataset(X, label=y)
    params = {
        "objective": "binary",
        "verbose": -1,
    }
    bst = lgb.Booster(params, train_data)

    # Train for 10 iterations
    num_iterations = 10
    for _ in range(num_iterations):
        bst.update()

    assert bst.current_iteration() == num_iterations
    assert bst.num_trees() == num_iterations

    # Get predictions before rollback
    pred_before = bst.predict(X_test)

    # Rollback one iteration
    result = bst.rollback_one_iter()

    # Verify rollback decremented both iteration count and tree count
    assert bst.current_iteration() == num_iterations - 1
    assert bst.num_trees() == num_iterations - 1
    # Verify it returns self for method chaining
    assert result is bst

    # Verify predictions actually changed (proves tree was removed, not just counter)
    pred_after = bst.predict(X_test)
    assert not np.allclose(pred_before, pred_after)

    # Verify multiple rollbacks work
    bst.rollback_one_iter()
    assert bst.current_iteration() == num_iterations - 2
    assert bst.num_trees() == num_iterations - 2


class NumpySequence(lgb.Sequence):
    def __init__(self, ndarray, batch_size):
        self.ndarray = ndarray
        self.batch_size = batch_size

    def __getitem__(self, idx):
        # The simple implementation is just a single "return self.ndarray[idx]"
        # The following is for demo and testing purpose.
        if isinstance(idx, numbers.Integral):
            return self.ndarray[idx]
        elif isinstance(idx, slice):
            if not (idx.step is None or idx.step == 1):
                raise NotImplementedError("No need to implement, caller will not set step by now")
            return self.ndarray[idx.start : idx.stop]
        elif isinstance(idx, list):
            return self.ndarray[idx]
        else:
            raise TypeError(f"Sequence Index must be an integer/list/slice, got {type(idx).__name__}")

    def __len__(self):
        return len(self.ndarray)


def _create_sequence_from_ndarray(data, num_seq, batch_size):
    if num_seq == 1:
        return NumpySequence(data, batch_size)

    nrow = data.shape[0]
    seqs = []
    seq_size = nrow // num_seq
    for start in range(0, nrow, seq_size):
        end = min(start + seq_size, nrow)
        seq = NumpySequence(data[start:end], batch_size)
        seqs.append(seq)
    return seqs


@pytest.mark.parametrize("sample_count", [11, 100, None])
@pytest.mark.parametrize("batch_size", [3, None])
@pytest.mark.parametrize("include_0_and_nan", [False, True])
@pytest.mark.parametrize("num_seq", [1, 3])
def test_sequence(tmpdir, sample_count, batch_size, include_0_and_nan, num_seq, rng):
    params = {"bin_construct_sample_cnt": sample_count}

    nrow = 50
    half_nrow = nrow // 2
    ncol = 11
    data = np.arange(nrow * ncol, dtype=np.float64).reshape((nrow, ncol))

    if include_0_and_nan:
        # whole col
        data[:, 0] = 0
        data[:, 1] = np.nan

        # half col
        data[:half_nrow, 3] = 0
        data[:half_nrow, 2] = np.nan

        data[half_nrow:-2, 4] = 0
        data[:half_nrow, 4] = np.nan

    X = data[:, :-1]
    Y = data[:, -1]

    npy_bin_fname = tmpdir / "data_from_npy.bin"
    seq_bin_fname = tmpdir / "data_from_seq.bin"

    # Create dataset from numpy array directly.
    ds = lgb.Dataset(X, label=Y, params=params)
    ds.save_binary(npy_bin_fname)

    # Create dataset using Sequence.
    seqs = _create_sequence_from_ndarray(X, num_seq, batch_size)
    seq_ds = lgb.Dataset(seqs, label=Y, params=params)
    seq_ds.save_binary(seq_bin_fname)

    assert filecmp.cmp(npy_bin_fname, seq_bin_fname)

    # Test for validation set.
    # Select some random rows as valid data.
    valid_idx = (rng.random(10) * nrow).astype(np.int32)
    valid_data = data[valid_idx, :]
    valid_X = valid_data[:, :-1]
    valid_Y = valid_data[:, -1]

    valid_npy_bin_fname = tmpdir / "valid_data_from_npy.bin"
    valid_seq_bin_fname = tmpdir / "valid_data_from_seq.bin"
    valid_seq2_bin_fname = tmpdir / "valid_data_from_seq2.bin"

    valid_ds = lgb.Dataset(valid_X, label=valid_Y, params=params, reference=ds)
    valid_ds.save_binary(valid_npy_bin_fname)

    # From Dataset constructor, with dataset from numpy array.
    valid_seqs = _create_sequence_from_ndarray(valid_X, num_seq, batch_size)
    valid_seq_ds = lgb.Dataset(valid_seqs, label=valid_Y, params=params, reference=ds)
    valid_seq_ds.save_binary(valid_seq_bin_fname)
    assert filecmp.cmp(valid_npy_bin_fname, valid_seq_bin_fname)

    # From Dataset.create_valid, with dataset from sequence.
    valid_seq_ds2 = seq_ds.create_valid(valid_seqs, label=valid_Y, params=params)
    valid_seq_ds2.save_binary(valid_seq2_bin_fname)
    assert filecmp.cmp(valid_npy_bin_fname, valid_seq2_bin_fname)


@pytest.mark.parametrize("num_seq", [1, 2])
def test_sequence_get_data(num_seq, rng):
    nrow = 20
    ncol = 11
    data = np.arange(nrow * ncol, dtype=np.float64).reshape((nrow, ncol))
    X = data[:, :-1]
    Y = data[:, -1]

    seqs = _create_sequence_from_ndarray(data=X, num_seq=num_seq, batch_size=6)
    seq_ds = lgb.Dataset(seqs, label=Y, params=None, free_raw_data=False).construct()
    assert seq_ds.get_data() == seqs

    used_indices = rng.choice(a=np.arange(nrow), size=nrow // 3, replace=False)
    subset_data = seq_ds.subset(used_indices).construct()
    np_assert_array_equal(subset_data.get_data(), X[sorted(used_indices)], strict=True)


def test_chunked_dataset():
    X_train, X_test, y_train, y_test = train_test_split(
        *load_breast_cancer(return_X_y=True), test_size=0.1, random_state=2
    )

    chunk_size = X_train.shape[0] // 10 + 1
    X_train = [X_train[i * chunk_size : (i + 1) * chunk_size, :] for i in range(X_train.shape[0] // chunk_size + 1)]
    X_test = [X_test[i * chunk_size : (i + 1) * chunk_size, :] for i in range(X_test.shape[0] // chunk_size + 1)]

    train_data = lgb.Dataset(X_train, label=y_train, params={"bin_construct_sample_cnt": 100})
    valid_data = train_data.create_valid(X_test, label=y_test, params={"bin_construct_sample_cnt": 100})
    train_data.construct()
    valid_data.construct()


def test_chunked_dataset_linear():
    X_train, X_test, y_train, y_test = train_test_split(
        *load_breast_cancer(return_X_y=True), test_size=0.1, random_state=2
    )
    chunk_size = X_train.shape[0] // 10 + 1
    X_train = [X_train[i * chunk_size : (i + 1) * chunk_size, :] for i in range(X_train.shape[0] // chunk_size + 1)]
    X_test = [X_test[i * chunk_size : (i + 1) * chunk_size, :] for i in range(X_test.shape[0] // chunk_size + 1)]
    params = {"bin_construct_sample_cnt": 100, "linear_tree": True}
    train_data = lgb.Dataset(X_train, label=y_train, params=params)
    valid_data = train_data.create_valid(X_test, label=y_test, params=params)
    train_data.construct()
    valid_data.construct()


def test_save_dataset_subset_and_load_from_file(tmp_path, rng):
    data = rng.standard_normal(size=(100, 2))
    params = {"max_bin": 50, "min_data_in_bin": 10}
    ds = lgb.Dataset(data, params=params)
    ds.subset([1, 2, 3, 5, 8]).save_binary(tmp_path / "subset.bin")
    lgb.Dataset(tmp_path / "subset.bin", params=params).construct()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("multi_target", [False, True])
def test_rebuild_keeps_constructed_labels(dtype, replace, multi_target):
    X = np.arange(300, dtype=np.float32).reshape(100, 3)
    y = np.arange(100, dtype=dtype)
    if multi_target:
        y = np.column_stack([y, y + 100])
        y[2, 0] = np.nan
    data = lgb.Dataset(X, y + 1 if replace else y, free_raw_data=False).construct()
    if replace:
        data.set_label(y)
    expected = y.copy()
    y[1] = 333
    data.set_categorical_feature([0]).construct()
    np.testing.assert_array_equal(data.get_field("label_matrix"), expected)
    np.testing.assert_array_equal(data.get_label(), np.nan_to_num(expected[:, 0]) if multi_target else expected)


def test_rebuilt_subset_keeps_labels_after_parent_update():
    y = np.arange(100, dtype=np.float32)
    parent = lgb.Dataset(y.reshape(-1, 1), y, free_raw_data=False).construct()
    subset = parent.subset([1, 3, 5]).construct()
    parent.set_label(y + 100)
    subset.set_categorical_feature([0]).construct()
    np.testing.assert_array_equal(subset.get_label(), [1, 3, 5])
    np.testing.assert_array_equal(subset.get_field("label"), [1, 3, 5])


def test_label_attribute_reads_lazily_and_returns_detached_snapshot(monkeypatch):
    original_get_field = lgb.Dataset.get_field
    reads = []

    def counted_get_field(self, name):
        if name in {"label", "label_matrix"}:
            reads.append(name)
        return original_get_field(self, name)

    monkeypatch.setattr(lgb.Dataset, "get_field", counted_get_field)
    y = np.arange(100, dtype=np.float32)
    data = lgb.Dataset(y.reshape(-1, 1).copy(), label=y).construct()
    subset = data.subset([1, 3, 5]).construct()
    y[0] = 42
    assert reads == []
    first = data.label
    assert first[0] == 0
    assert data.get_label() is first
    first[0] = 123
    assert original_get_field(data, "label")[0] == 0
    assert reads == ["label"]

    data.set_label(y)
    assert reads == ["label"]
    assert data.get_label()[0] == 42
    np.testing.assert_array_equal(subset.label, [1, 3, 5])
    assert reads == ["label"] * 3


def test_label_available_while_rebuild_pending():
    y = np.arange(100, dtype=np.float32)
    labels = np.column_stack([y, y + 1])
    labels[:3, 0] = [np.nan, np.inf, -np.inf]
    data = lgb.Dataset(y.reshape(-1, 1), labels, free_raw_data=False).construct()
    expected = data.get_field("label")
    data.set_categorical_feature([0])
    np.testing.assert_array_equal(data.get_label(), expected)
    data.label[4] = -1
    np.testing.assert_array_equal(data.construct().get_label(), expected)


@pytest.mark.parametrize(("field", "arrow"), [("label", False), ("label", True), ("target", True)])
def test_set_field_replaces_cached_label(field, arrow):
    y = np.arange(100, dtype=np.float32)
    data = lgb.Dataset(y.reshape(-1, 1), label=y).construct()
    first = data.get_label()
    replacement = y + 10
    data.set_field(field, pytest.importorskip("pyarrow").array(replacement) if arrow else replacement)
    replacement[:] = -1
    np.testing.assert_array_equal(first, y)
    np.testing.assert_array_equal(data.label, y + 10)
    assert data.get_label() is data.label
    with pytest.raises(lgb.basic.FalcataError, match="Length of labels"):
        data.set_field("label", y[:-1])
    np.testing.assert_array_equal(data.get_label(), y + 10)


@pytest.mark.parametrize(
    ("source", "initial", "requested"),
    [
        ("binary", None, 1),
        ("binary", None, "name:y"),
        ("header", None, "name:y"),
        ("header", "name:y", 0),
        ("text", None, ""),
        ("array", None, 1),
        ("set_label", None, 1),
        ("set_field", None, 1),
    ],
)
def test_file_dataset_rebuild_matches_fresh_training(tmp_path, source, initial, requested):
    path = tmp_path / "labels.csv"
    y = np.arange(200, dtype=np.float32)
    values = np.column_stack([y, y % 7, y % 3])
    params = {"device_type": "cpu", "num_threads": 2, "verbosity": -1}
    if source == "binary":
        lgb.Dataset(values[:, 1:], y, params=params).save_binary(path)
    else:
        header = "y,a,b" if source == "header" else ""
        np.savetxt(path, values, fmt="%d", delimiter=",", header=header, comments="")
        params["header"] = bool(header)
    original = params.copy()
    if initial is not None:
        original["label_column"] = initial
    own = y + 50 if source in {"array", "set_label", "set_field"} else None
    data = lgb.Dataset(path, own if source == "array" else None, params=original, free_raw_data=False).construct()
    if source == "set_label":
        data.set_label(own)
    elif source == "set_field":
        data.set_field("label", own)
    params["label_column"] = requested
    rebuilt = lgb.train(params, data, 3)
    fresh = lgb.Dataset(path, own, params=params, free_raw_data=False)
    expected = lgb.train(params, fresh, 3)
    np.testing.assert_array_equal(fresh.get_label(), y if own is None else own)
    np.testing.assert_array_equal(data.get_label(), fresh.get_label())
    np.testing.assert_array_equal(data.get_field("label"), fresh.get_field("label"))
    assert rebuilt.model_to_string().split("\nparameters:")[0] == expected.model_to_string().split("\nparameters:")[0]


def test_missing_labels_before_construction(tmp_path):
    y = np.arange(100, dtype=np.float32)
    parent = lgb.Dataset(y.reshape(-1, 1), y)
    for data in [lgb.Dataset(tmp_path / "train.csv"), parent.subset([1, 3, 5])]:
        assert data.label is None
        with pytest.raises(Exception, match="Cannot get label before construct Dataset"):
            data.get_label()


def test_unconstructed_dataset_with_public_label_pickle_state():
    y = np.arange(100, dtype=np.float32)
    data = lgb.Dataset.__new__(lgb.Dataset)
    data.__setstate__({"data": y.reshape(-1, 1), "label": y, "free_raw_data": False})
    np.testing.assert_array_equal(data.construct().get_label(), y)
    np.testing.assert_array_equal(data.set_categorical_feature([0]).construct().get_label(), y)


@pytest.mark.parametrize("module", ["pyarrow", "polars"])
def test_single_column_table_labels(module):
    lib = pytest.importorskip(module)
    y = np.arange(100, dtype=np.float32)
    make_table = lib.table if module == "pyarrow" else lib.DataFrame
    data = lgb.Dataset(y.reshape(-1, 1), label=make_table({"target": y})).construct()
    np.testing.assert_array_equal(data.get_label(), y)


def test_subset_group():
    rank_example_dir = Path(__file__).absolute().parents[2] / "examples" / "lambdarank"
    X_train, y_train = load_svmlight_file(str(rank_example_dir / "rank.train"))
    q_train = np.loadtxt(str(rank_example_dir / "rank.train.query"))
    lgb_train = lgb.Dataset(X_train, y_train, group=q_train)
    assert len(lgb_train.get_group()) == 201
    subset = lgb_train.subset(list(range(10))).construct()
    subset_group = subset.get_group()
    assert len(subset_group) == 2
    assert subset_group[0] == 1
    assert subset_group[1] == 9


def test_subset_construct_delivers_weight_queued_before_construction(rng_fixed_seed):
    # set_weight() on a not-yet-constructed subset stores the weights on the
    # Python object; the subset branch of construct() must deliver them to the
    # C++ Dataset (it re-applies group and position there, and weight used to
    # be silently dropped, making models weight-invariant).
    X = rng_fixed_seed.uniform(size=(300, 5))
    y = rng_fixed_seed.uniform(size=300)
    indices = list(range(0, 300, 2))
    weight = np.where(rng_fixed_seed.uniform(size=len(indices)) < 0.2, 10.0, 1.0)
    params = {
        "objective": "regression",
        "min_data_in_leaf": 5,
        "num_leaves": 7,
        "seed": 42,
        "num_threads": 1,
        "verbose": -1,
    }

    parent = lgb.Dataset(X, label=y, free_raw_data=False)
    subset_weighted = parent.subset(indices)
    subset_weighted.set_weight(weight)
    subset_uniform = parent.subset(indices)

    bst_weighted = lgb.train(params, subset_weighted, num_boost_round=5)
    bst_uniform = lgb.train(params, subset_uniform, num_boost_round=5)

    # the queued weights reach the constructed C++ Dataset ...
    expected_weight = weight.astype(np.float32)
    np_assert_array_equal(subset_weighted.get_field("weight"), expected_weight, strict=True)
    np_assert_array_equal(subset_weighted.get_weight(), expected_weight, strict=True)
    assert subset_uniform.get_field("weight") is None

    # ... and actually change the trained model
    assert not np.allclose(bst_weighted.predict(X), bst_uniform.predict(X))


def test_add_features_throws_if_num_data_unequal(rng):
    X1 = rng.uniform(size=(100, 1))
    X2 = rng.uniform(size=(10, 1))
    d1 = lgb.Dataset(X1).construct()
    d2 = lgb.Dataset(X2).construct()
    with pytest.raises(
        lgb.basic.FalcataError, match="Cannot add features from other Dataset with a different number of rows"
    ):
        d1.add_features_from(d2)


def test_add_features_throws_if_datasets_unconstructed(rng):
    X1 = rng.uniform(size=(100, 1))
    X2 = rng.uniform(size=(100, 1))
    err_msg = "Both source and target Datasets must be constructed before adding features"
    d1 = lgb.Dataset(X1)
    d2 = lgb.Dataset(X2)
    with pytest.raises(ValueError, match=err_msg):
        d1.add_features_from(d2)
    d1 = lgb.Dataset(X1).construct()
    d2 = lgb.Dataset(X2)
    with pytest.raises(ValueError, match=err_msg):
        d1.add_features_from(d2)
    d1 = lgb.Dataset(X1)
    d2 = lgb.Dataset(X2).construct()
    with pytest.raises(ValueError, match=err_msg):
        d1.add_features_from(d2)


def test_add_features_equal_data_on_alternating_used_unused(tmp_path, rng):
    X = rng.uniform(size=(100, 5))
    X[:, [1, 3]] = 0
    names = [f"col_{i}" for i in range(5)]
    for j in range(1, 5):
        d1 = lgb.Dataset(X[:, :j], feature_name=names[:j]).construct()
        d2 = lgb.Dataset(X[:, j:], feature_name=names[j:]).construct()
        d1.add_features_from(d2)
        d1name = tmp_path / "d1.txt"
        d1._dump_text(d1name)
        d = lgb.Dataset(X, feature_name=names).construct()
        dname = tmp_path / "d.txt"
        d._dump_text(dname)
        with open(d1name, "rt") as d1f:
            d1txt = d1f.read()
        with open(dname, "rt") as df:
            dtxt = df.read()
        assert dtxt == d1txt


def test_add_features_same_booster_behaviour(tmp_path, rng):
    X = rng.uniform(size=(100, 5))
    X[:, [1, 3]] = 0
    names = [f"col_{i}" for i in range(5)]
    for j in range(1, 5):
        d1 = lgb.Dataset(X[:, :j], feature_name=names[:j]).construct()
        d2 = lgb.Dataset(X[:, j:], feature_name=names[j:]).construct()
        d1.add_features_from(d2)
        d = lgb.Dataset(X, feature_name=names).construct()
        y = rng.uniform(size=(100,))
        d1.set_label(y)
        d.set_label(y)
        # deterministic: the two boosters are trained separately and compared by
        # model text, which needs bit-reproducible training on CUDA.
        booster_params = {"deterministic": True, "verbose": -1}
        b1 = lgb.Booster(train_set=d1, params=booster_params)
        b = lgb.Booster(train_set=d, params=booster_params)
        for _ in range(10):
            b.update()
            b1.update()
        dname = tmp_path / "d.txt"
        d1name = tmp_path / "d1.txt"
        b1.save_model(d1name)
        b.save_model(dname)
        with open(dname, "rt") as df:
            dtxt = df.read()
        with open(d1name, "rt") as d1f:
            d1txt = d1f.read()
        assert dtxt == d1txt


def test_add_features_from_different_sources(rng):
    pd = pytest.importorskip("pandas")
    n_row = 100
    n_col = 5
    X = rng.uniform(size=(n_row, n_col))
    xxs = [X, sparse.csr_matrix(X), pd.DataFrame(X)]
    names = [f"col_{i}" for i in range(n_col)]
    seq = _create_sequence_from_ndarray(X, 1, 30)
    seq_ds = lgb.Dataset(seq, feature_name=names, free_raw_data=False).construct()
    npy_list_ds = lgb.Dataset(
        [X[: n_row // 2, :], X[n_row // 2 :, :]], feature_name=names, free_raw_data=False
    ).construct()
    immergeable_dds = [seq_ds, npy_list_ds]
    for x_1 in xxs:
        # test that method works even with free_raw_data=True
        d1 = lgb.Dataset(x_1, feature_name=names, free_raw_data=True).construct()
        d2 = lgb.Dataset(x_1, feature_name=names, free_raw_data=True).construct()
        d1.add_features_from(d2)
        assert d1.data is None

        # test that method works but sets raw data to None in case of immergeable data types
        d1 = lgb.Dataset(x_1, feature_name=names, free_raw_data=False).construct()
        for d2 in immergeable_dds:
            d1.add_features_from(d2)
            assert d1.data is None

        # test that method works for different data types
        d1 = lgb.Dataset(x_1, feature_name=names, free_raw_data=False).construct()
        res_feature_names = deepcopy(names)
        for idx, x_2 in enumerate(xxs, 2):
            original_type = type(d1.get_data())
            d2 = lgb.Dataset(x_2, feature_name=names, free_raw_data=False).construct()
            d1.add_features_from(d2)
            assert isinstance(d1.get_data(), original_type)
            assert d1.get_data().shape == (n_row, n_col * idx)
            res_feature_names += [f"D{idx}_{name}" for name in names]
            assert d1.feature_name == res_feature_names


def test_add_features_does_not_fail_if_initial_dataset_has_zero_informative_features(capsys, rng):
    arr_a = np.zeros((100, 1), dtype=np.float32)
    arr_b = rng.uniform(size=(100, 5))

    dataset_a = lgb.Dataset(arr_a, params={"verbose": 0}).construct()
    expected_msg = (
        "[Falcata] [Warning] There are no meaningful features which satisfy "
        "the provided configuration. Decreasing Dataset parameters min_data_in_bin "
        "or min_data_in_leaf and re-constructing Dataset might resolve this warning.\n"
    )
    log_lines = capsys.readouterr().out
    assert expected_msg in log_lines

    dataset_b = lgb.Dataset(arr_b).construct()

    original_handle = dataset_a._handle.value
    dataset_a.add_features_from(dataset_b)
    assert dataset_a.num_feature() == 6
    assert dataset_a.num_data() == 100
    assert dataset_a._handle.value == original_handle


def test_cegb_affects_behavior(tmp_path, rng):
    X = rng.uniform(size=(100, 5))
    X[:, [1, 3]] = 0
    y = rng.uniform(size=(100,))
    names = [f"col_{i}" for i in range(5)]
    ds = lgb.Dataset(X, feature_name=names).construct()
    ds.set_label(y)
    base = lgb.Booster(train_set=ds)
    for _ in range(10):
        base.update()
    basename = tmp_path / "basename.txt"
    base.save_model(basename)
    with open(basename, "rt") as f:
        basetxt = f.read()
    # Set extremely harsh penalties, so CEGB will block most splits.
    cases = [
        {"cegb_penalty_feature_coupled": [50, 100, 10, 25, 30]},
        {"cegb_penalty_feature_lazy": [1, 2, 3, 4, 5]},
        {"cegb_penalty_split": 1},
    ]
    for case in cases:
        booster = lgb.Booster(train_set=ds, params=case)
        for _ in range(10):
            booster.update()
        casename = tmp_path / "casename.txt"
        booster.save_model(casename)
        with open(casename, "rt") as f:
            casetxt = f.read()
        assert basetxt != casetxt


def test_cegb_scaling_equalities(tmp_path, rng):
    X = rng.uniform(size=(100, 5))
    X[:, [1, 3]] = 0
    y = rng.uniform(size=(100,))
    names = [f"col_{i}" for i in range(5)]
    ds = lgb.Dataset(X, feature_name=names).construct()
    ds.set_label(y)
    # Compare pairs of penalties, to ensure scaling works as intended
    pairs = [
        (
            {"cegb_penalty_feature_coupled": [1, 2, 1, 2, 1]},
            {"cegb_penalty_feature_coupled": [0.5, 1, 0.5, 1, 0.5], "cegb_tradeoff": 2},
        ),
        (
            {"cegb_penalty_feature_lazy": [0.01, 0.02, 0.03, 0.04, 0.05]},
            {"cegb_penalty_feature_lazy": [0.005, 0.01, 0.015, 0.02, 0.025], "cegb_tradeoff": 2},
        ),
        ({"cegb_penalty_split": 1}, {"cegb_penalty_split": 2, "cegb_tradeoff": 0.5}),
    ]
    for p1, p2 in pairs:
        # the two models are compared bit for bit: unset device_type trains on CUDA when a GPU is usable, where
        # non-quantized training repeats only with the deterministic histograms (opt-in since 1.2; CPU ignores the key)
        p1 = {**p1, "cuda_plan": "auto,nonquant_deterministic:on"}
        p2 = {**p2, "cuda_plan": "auto,nonquant_deterministic:on"}
        booster1 = lgb.Booster(train_set=ds, params=p1)
        booster2 = lgb.Booster(train_set=ds, params=p2)
        for _ in range(10):
            booster1.update()
            booster2.update()
        p1name = tmp_path / "p1.txt"
        # Reset booster1's parameters to p2, so the parameter section of the file matches.
        booster1.reset_parameter(p2)
        booster1.save_model(p1name)
        with open(p1name, "rt") as f:
            p1txt = f.read()
        p2name = tmp_path / "p2.txt"
        booster2.save_model(p2name)
        with open(p2name, "rt") as f:
            p2txt = f.read()
        assert p1txt == p2txt


def test_consistent_state_for_dataset_fields():
    def check_asserts(data):
        np.testing.assert_allclose(data.label, data.get_label())
        np.testing.assert_allclose(data.label, data.get_field("label"))
        assert not np.isnan(data.label[0])
        assert not np.isinf(data.label[1])
        np.testing.assert_allclose(data.weight, data.get_weight())
        np.testing.assert_allclose(data.weight, data.get_field("weight"))
        assert not np.isnan(data.weight[0])
        assert not np.isinf(data.weight[1])
        np.testing.assert_allclose(data.init_score, data.get_init_score())
        np.testing.assert_allclose(data.init_score, data.get_field("init_score"))
        assert not np.isnan(data.init_score[0])
        assert not np.isinf(data.init_score[1])
        assert np.all(np.isclose([data.label[0], data.weight[0], data.init_score[0]], data.label[0]))
        assert data.label[1] == pytest.approx(data.weight[1])
        assert data.feature_name == data.get_feature_name()

    X, y = load_breast_cancer(return_X_y=True)
    sequence = np.ones(y.shape[0])
    sequence[0] = np.nan
    sequence[1] = np.inf
    feature_names = [f"f{i}" for i in range(X.shape[1])]
    lgb_data = lgb.Dataset(X, sequence, weight=sequence, init_score=sequence, feature_name=feature_names).construct()
    check_asserts(lgb_data)
    lgb_data = lgb.Dataset(X, y).construct()
    lgb_data.set_label(sequence)
    lgb_data.set_weight(sequence)
    lgb_data.set_init_score(sequence)
    lgb_data.set_feature_name(feature_names)
    check_asserts(lgb_data)


def test_dataset_construction_overwrites_user_provided_metadata_fields():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])

    position = np.array([0.0, 1.0], dtype=np.float32)

    dtrain = lgb.Dataset(
        X,
        params={"min_data_in_bin": 1, "min_data_in_leaf": 1, "verbosity": -1},
        group=[1, 1],
        init_score=[0.312, 0.708],
        label=[1, 2],
        position=position,
        weight=[0.5, 1.5],
    )

    # unconstructed, get_* methods should return whatever was provided
    assert dtrain.group == [1, 1]
    assert dtrain.get_group() == [1, 1]
    assert dtrain.init_score == [0.312, 0.708]
    assert dtrain.get_init_score() == [0.312, 0.708]
    assert dtrain.label == [1, 2]
    assert dtrain.get_label() == [1, 2]
    np_assert_array_equal(dtrain.position, np.array([0.0, 1.0], dtype=np.float32), strict=True)
    np_assert_array_equal(dtrain.get_position(), np.array([0.0, 1.0], dtype=np.float32), strict=True)
    assert dtrain.weight == [0.5, 1.5]
    assert dtrain.get_weight() == [0.5, 1.5]

    # before construction, get_field() should raise an exception
    for field_name in ["group", "init_score", "label", "position", "weight"]:
        with pytest.raises(Exception, match=f"Cannot get {field_name} before construct Dataset"):
            dtrain.get_field(field_name)

    # constructed, get_* methods should return numpy arrays, even when the provided
    # input was a list of floats or ints
    dtrain.construct()
    expected_group = np.array([1, 1], dtype=np.int32)
    np_assert_array_equal(dtrain.group, expected_group, strict=True)
    np_assert_array_equal(dtrain.get_group(), expected_group, strict=True)
    # get_field("group") returns a numpy array with boundaries, instead of size
    np_assert_array_equal(dtrain.get_field("group"), np.array([0, 1, 2], dtype=np.int32), strict=True)

    expected_init_score = np.array(
        [0.312, 0.708],
    )
    np_assert_array_equal(dtrain.init_score, expected_init_score, strict=True)
    np_assert_array_equal(dtrain.get_init_score(), expected_init_score, strict=True)
    np_assert_array_equal(dtrain.get_field("init_score"), expected_init_score, strict=True)

    expected_label = np.array([1, 2], dtype=np.float32)
    np_assert_array_equal(dtrain.label, expected_label, strict=True)
    np_assert_array_equal(dtrain.get_label(), expected_label, strict=True)
    np_assert_array_equal(dtrain.get_field("label"), expected_label, strict=True)

    # NOTE: "position" is converted to int32 on the C++ side and remapped to dense
    # internal indices in encounter order. Here the input [0, 1] is already dense
    # starting from 0 in encounter order, so the remap is the identity.
    expected_position = np.array([0, 1], dtype=np.int32)
    np_assert_array_equal(dtrain.position, expected_position, strict=True)
    np_assert_array_equal(dtrain.get_position(), expected_position, strict=True)
    np_assert_array_equal(dtrain.get_field("position"), expected_position, strict=True)

    expected_weight = np.array([0.5, 1.5], dtype=np.float32)
    np_assert_array_equal(dtrain.weight, expected_weight, strict=True)
    np_assert_array_equal(dtrain.get_weight(), expected_weight, strict=True)
    np_assert_array_equal(dtrain.get_field("weight"), expected_weight, strict=True)


def test_set_position_updates_self_position_with_remapped_int32_values():
    # Position values are remapped to dense int32 indices in the order they are first
    # encountered. With input [3, 1, 0, 2, 4, 3, 1, 0, 2, 4]:
    #   3 -> 0 (first encountered), 1 -> 1, 0 -> 2, 2 -> 3, 4 -> 4
    X = np.arange(20, dtype=np.float64).reshape(10, 2)
    y = np.arange(10, dtype=np.float64)
    position = np.array([3, 1, 0, 2, 4, 3, 1, 0, 2, 4], dtype=np.int64)
    expected = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=np.int32)

    # set via constructor
    dtrain = lgb.Dataset(
        X,
        label=y,
        position=position,
        params={"min_data_in_bin": 1, "min_data_in_leaf": 1, "verbosity": -1},
    ).construct()
    np_assert_array_equal(dtrain.position, expected, strict=True)
    np_assert_array_equal(dtrain.get_position(), expected, strict=True)
    np_assert_array_equal(dtrain.get_field("position"), expected, strict=True)

    # set via set_position() on an already-constructed Dataset
    dtrain2 = lgb.Dataset(
        X,
        label=y,
        params={"min_data_in_bin": 1, "min_data_in_leaf": 1, "verbosity": -1},
    ).construct()
    dtrain2.set_position(position)
    np_assert_array_equal(dtrain2.position, expected, strict=True)
    np_assert_array_equal(dtrain2.get_position(), expected, strict=True)
    np_assert_array_equal(dtrain2.get_field("position"), expected, strict=True)


def test_dataset_construction_with_high_cardinality_categorical_succeeds(rng):
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame({"x1": rng.integers(low=0, high=5_000, size=(10_000,))})
    y = rng.uniform(size=(10_000,))
    ds = lgb.Dataset(X, y, categorical_feature=["x1"])
    ds.construct()
    assert ds.num_data() == 10_000
    assert ds.num_feature() == 1


def test_choose_param_value():
    original_params = {
        "local_listen_port": 1234,
        "port": 2222,
        "metric": "auc",
        "num_trees": 81,
        "n_iter": 13,
    }

    # should resolve duplicate aliases, and prefer the main parameter
    params = lgb.basic._choose_param_value(
        main_param_name="local_listen_port", params=original_params, default_value=5555
    )
    assert params["local_listen_port"] == 1234
    assert "port" not in params

    # should choose the highest priority alias and set that value on main param
    # if only aliases are used
    params = lgb.basic._choose_param_value(main_param_name="num_iterations", params=params, default_value=17)
    assert params["num_iterations"] == 13
    assert "num_trees" not in params
    assert "n_iter" not in params

    # should use the default if main param and aliases are missing
    params = lgb.basic._choose_param_value(main_param_name="learning_rate", params=params, default_value=0.789)
    assert params["learning_rate"] == 0.789

    # all changes should be made on copies and not modify the original
    expected_params = {
        "local_listen_port": 1234,
        "port": 2222,
        "metric": "auc",
        "num_trees": 81,
        "n_iter": 13,
    }
    assert original_params == expected_params


def test_choose_param_value_preserves_nones():
    # preserves None found for main param and still removes aliases
    params = lgb.basic._choose_param_value(
        main_param_name="num_threads",
        params={"num_threads": None, "n_jobs": 4, "objective": "regression"},
        default_value=2,
    )
    assert params == {"num_threads": None, "objective": "regression"}

    # correctly chooses value when only an alias is provided
    params = lgb.basic._choose_param_value(
        main_param_name="num_threads", params={"n_jobs": None, "objective": "regression"}, default_value=2
    )
    assert params == {"num_threads": None, "objective": "regression"}

    # adds None if that's given as the default and param not found
    params = lgb.basic._choose_param_value(
        main_param_name="min_data_in_leaf", params={"objective": "regression"}, default_value=None
    )
    assert params == {"objective": "regression", "min_data_in_leaf": None}


@pytest.mark.parametrize("objective_alias", sorted(lgb.basic._ConfigAliases.get("objective")))
def test_choose_param_value_objective(objective_alias):
    # If callable is found in objective
    params = {objective_alias: dummy_obj}
    params = lgb.basic._choose_param_value(main_param_name="objective", params=params, default_value=None)
    assert params["objective"] == dummy_obj

    # Value in params should be preferred to the default_value passed from keyword arguments
    params = {objective_alias: dummy_obj}
    params = lgb.basic._choose_param_value(main_param_name="objective", params=params, default_value=mse_obj)
    assert params["objective"] == dummy_obj

    # None of objective or its aliases in params, but default_value is callable.
    params = {}
    params = lgb.basic._choose_param_value(main_param_name="objective", params=params, default_value=mse_obj)
    assert params["objective"] == mse_obj


@pytest.mark.parametrize("collection", ["1d_np", "2d_np", "pd_float", "pd_str", "1d_list", "2d_list"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_list_to_1d_numpy(collection, dtype, rng):
    collection2y = {
        "1d_np": rng.uniform(size=(10,)),
        "2d_np": rng.uniform(size=(10, 1)),
        "pd_float": rng.uniform(size=(10,)),
        "pd_str": ["a", "b"],
        "1d_list": [1] * 10,
        "2d_list": [[1], [2]],
    }
    y = collection2y[collection]
    custom_name = "my_custom_variable"

    if collection.startswith("pd"):
        pd = pytest.importorskip("pandas")
        y = pd.Series(y)
        if pd.api.types.is_object_dtype(y):
            with pytest.raises(
                ValueError,
                match=r"pandas dtypes must be int, float or bool\.\nFields with bad pandas dtypes: 0: object",
            ):
                lgb.basic._list_to_1d_numpy(data=y, dtype=np.float32, name=custom_name)
            return
        elif pd.api.types.is_string_dtype(y):
            with pytest.raises(
                ValueError, match=r"pandas dtypes must be int, float or bool\.\nFields with bad pandas dtypes: 0: str"
            ):
                lgb.basic._list_to_1d_numpy(data=y, dtype=np.float32, name=custom_name)
            return

    if isinstance(y, np.ndarray) and len(y.shape) == 2:
        with pytest.warns(UserWarning, match="column-vector"):
            lgb.basic._list_to_1d_numpy(data=y, dtype=np.float32, name=custom_name)
        return
    elif isinstance(y, list) and isinstance(y[0], list):
        err_msg = (
            rf"Wrong type\(list\) for {custom_name}.\n"
            r"It should be list, numpy 1-D array or pandas Series"
        )
        with pytest.raises(TypeError, match=err_msg):
            lgb.basic._list_to_1d_numpy(data=y, dtype=np.float32, name=custom_name)
        return

    result = lgb.basic._list_to_1d_numpy(data=y, dtype=dtype, name=custom_name)
    assert result.size == 10
    assert result.dtype == dtype


@pytest.mark.parametrize("init_score_type", ["array", "dataframe", "list"])
def test_init_score_for_multiclass_classification(init_score_type, rng):
    init_score = [[i * 10 + j for j in range(3)] for i in range(10)]
    if init_score_type == "array":
        init_score = np.array(init_score)
    elif init_score_type == "dataframe":
        pd = pytest.importorskip("pandas")
        init_score = pd.DataFrame(init_score)
    data = rng.uniform(size=(10, 2))
    ds = lgb.Dataset(data, init_score=init_score).construct()
    np.testing.assert_equal(ds.get_field("init_score"), init_score)
    np.testing.assert_equal(ds.init_score, init_score)


def test_smoke_custom_parser(tmp_path):
    data_path = Path(__file__).absolute().parents[2] / "examples" / "binary_classification" / "binary.train"
    parser_config_file = tmp_path / "parser.ini"
    with open(parser_config_file, "w") as fout:
        fout.write('{"className": "dummy", "id": "1"}')

    data = lgb.Dataset(data_path, params={"parser_config_file": parser_config_file})
    with pytest.raises(
        lgb.basic.FalcataError, match="Cannot find parser class 'dummy', please register first or check config format"
    ):
        data.construct()


def test_param_aliases():
    aliases = lgb.basic._ConfigAliases.aliases
    assert isinstance(aliases, dict)
    assert len(aliases) > 100
    assert all(isinstance(i, list) for i in aliases.values())
    assert all(len(i) >= 1 for i in aliases.values())
    assert all(k in v for k, v in aliases.items())
    assert lgb.basic._ConfigAliases.get("config", "task") == {"config", "config_file", "task", "task_type"}
    assert lgb.basic._ConfigAliases.get_sorted("min_data_in_leaf") == [
        "min_data_in_leaf",
        "min_data",
        "min_samples_leaf",
        "min_child_samples",
        "min_data_per_leaf",
    ]


def _bad_gradients(preds, _):
    rng = np.random.default_rng()
    # "bad" = 1 element too many
    size = (len(preds) + 1,)
    return rng.standard_normal(size=size), rng.uniform(size=size)


def _good_gradients(preds, _):
    rng = np.random.default_rng()
    return rng.standard_normal(size=preds.shape), rng.uniform(size=preds.shape)


def test_custom_objective_safety(rng):
    nrows = 100
    X = rng.standard_normal(size=(nrows, 5))
    y_binary = np.arange(nrows) % 2
    classes = [0, 1, 2]
    nclass = len(classes)
    y_multiclass = np.arange(nrows) % nclass
    ds_binary = lgb.Dataset(X, y_binary).construct()
    ds_multiclass = lgb.Dataset(X, y_multiclass).construct()
    bad_bst_binary = lgb.Booster({"objective": "none"}, ds_binary)
    good_bst_binary = lgb.Booster({"objective": "none"}, ds_binary)
    bad_bst_multi = lgb.Booster({"objective": "none", "num_class": nclass}, ds_multiclass)
    good_bst_multi = lgb.Booster({"objective": "none", "num_class": nclass}, ds_multiclass)
    good_bst_binary.update(fobj=_good_gradients)
    with pytest.raises(ValueError, match=re.escape("number of models per one iteration (1)")):
        bad_bst_binary.update(fobj=_bad_gradients)
    good_bst_multi.update(fobj=_good_gradients)
    with pytest.raises(ValueError, match=re.escape(f"number of models per one iteration ({nclass})")):
        bad_bst_multi.update(fobj=_bad_gradients)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("feature_name", [["x1", "x2"], "auto"])
def test_no_copy_when_single_float_dtype_dataframe(dtype, feature_name, rng):
    pd = pytest.importorskip("pandas")
    X = rng.uniform(size=(10, 2)).astype(dtype)
    # copy=False is necessary because starting with pandas 3.0, pd.DataFrame() creates
    # a copy of the input numpy array by default
    # ref: https://github.com/pandas-dev/pandas/issues/58913
    df = pd.DataFrame(X, copy=False)
    built_data = lgb.basic._data_from_pandas(
        data=df, feature_name=feature_name, categorical_feature="auto", pandas_categorical=None
    )[0]
    assert built_data.dtype == dtype
    assert np.shares_memory(X, built_data)


@pytest.mark.parametrize("feature_name", [["x1"], [42], "auto"])
@pytest.mark.parametrize("categories", ["seen", "unseen"])
def test_categorical_code_conversion_doesnt_modify_original_data(feature_name, categories, rng):
    pd = pytest.importorskip("pandas")
    X = rng.choice(a=["a", "b"], size=(100, 1))
    column_name = "a" if feature_name == "auto" else feature_name[0]
    df = pd.DataFrame(X.copy(), columns=[column_name], dtype="category")
    if categories == "seen":
        pandas_categorical = [["a", "b"]]
    else:
        pandas_categorical = [["a"]]
    data = lgb.basic._data_from_pandas(
        data=df,
        feature_name=feature_name,
        categorical_feature="auto",
        pandas_categorical=pandas_categorical,
    )[0]
    # check that the original data wasn't modified
    np.testing.assert_equal(df[column_name], X[:, 0])
    # check that the built data has the codes
    if categories == "seen":
        # if all categories were seen during training we just take the codes
        codes = df[column_name].cat.codes
    else:
        # if we only saw 'a' during training we just replace its code
        # and leave the rest as nan
        a_code = df[column_name].cat.categories.get_loc("a")
        codes = np.where(df[column_name] == "a", a_code, np.nan)
    np.testing.assert_equal(codes, data[:, 0])


def test_pandas_categorical_preserves_float32_dtype():
    pd = pytest.importorskip("pandas")
    # float32 + categorical with missing stays float32
    df = pd.DataFrame(
        {
            "num": np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float32),
            "cat": pd.Categorical(["a", "b", None, "a"]),
        }
    )
    arr, _, _, cats = lgb.basic._data_from_pandas(
        data=df, feature_name="auto", categorical_feature="auto", pandas_categorical=None
    )
    assert arr.dtype == np.float32
    np.testing.assert_array_equal(arr[:, 0], df["num"].to_numpy())
    np.testing.assert_array_equal(arr[:, 1], np.array([0.0, 1.0, np.nan, 0.0], dtype=np.float32))

    # Validation with unseen category via pandas_categorical produces NaN and stays float32
    df_val = pd.DataFrame(
        {
            "num": np.array([5.5, 6.5], dtype=np.float32),
            "cat": pd.Categorical(["b", "unseen"]),
        }
    )
    arr_val, _, _, _ = lgb.basic._data_from_pandas(
        data=df_val, feature_name="auto", categorical_feature="auto", pandas_categorical=cats
    )
    assert arr_val.dtype == np.float32
    np.testing.assert_array_equal(arr_val[:, 1], np.array([1.0, np.nan], dtype=np.float32))

    # float64 + categorical remains float64
    df64 = pd.DataFrame(
        {
            "num": np.array([1.5, 2.5], dtype=np.float64),
            "cat": pd.Categorical(["a", None]),
        }
    )
    arr64, _, _, _ = lgb.basic._data_from_pandas(
        data=df64, feature_name="auto", categorical_feature="auto", pandas_categorical=None
    )
    assert arr64.dtype == np.float64

    # All-categorical DataFrame becomes float32
    df_cat = pd.DataFrame({"c0": pd.Categorical(["x", "y", None]), "c1": pd.Categorical(["m", "n", "m"])})
    arr_cat, _, _, _ = lgb.basic._data_from_pandas(
        data=df_cat, feature_name="auto", categorical_feature="auto", pandas_categorical=None
    )
    assert arr_cat.dtype == np.float32


@pytest.mark.parametrize("min_data_in_bin", [2, 10])
def test_feature_num_bin(min_data_in_bin, rng):
    X = np.vstack(
        [
            rng.uniform(size=(100,)),
            np.array([1, 2] * 50),
            np.array([0, 1, 2] * 33 + [0]),
            np.array([1, 2] * 49 + 2 * [np.nan]),
            np.zeros(100),
            rng.choice(a=[0, 1], size=(100,)),
        ]
    ).T
    n_continuous = X.shape[1] - 1
    feature_name = [f"x{i}" for i in range(n_continuous)] + ["cat1"]
    ds_kwargs = {
        "params": {"min_data_in_bin": min_data_in_bin},
        "categorical_feature": [n_continuous],  # last feature
    }
    ds = lgb.Dataset(X, feature_name=feature_name, **ds_kwargs).construct()
    expected_num_bins = [
        100 // min_data_in_bin + 1,  # extra bin for zero
        3,  # 0, 1, 2
        3,  # 0, 1, 2
        4,  # 0, 1, 2 + nan
        0,  # unused
        3,  # 0, 1 + nan
    ]
    actual_num_bins = [ds.feature_num_bin(i) for i in range(X.shape[1])]
    assert actual_num_bins == expected_num_bins
    # test using defined feature names
    bins_by_name = [ds.feature_num_bin(name) for name in feature_name]
    assert bins_by_name == expected_num_bins
    # test using default feature names
    ds_no_names = lgb.Dataset(X, **ds_kwargs).construct()
    default_names = [f"Column_{i}" for i in range(X.shape[1])]
    bins_by_default_name = [ds_no_names.feature_num_bin(name) for name in default_names]
    assert bins_by_default_name == expected_num_bins
    # check for feature indices outside of range
    num_features = X.shape[1]
    with pytest.raises(
        lgb.basic.FalcataError,
        match=(
            f"Tried to retrieve number of bins for feature index {num_features}, "
            f"but the valid feature indices are \\[0, {num_features - 1}\\]."
        ),
    ):
        ds.feature_num_bin(num_features)


def test_feature_num_bin_with_max_bin_by_feature(rng):
    X = rng.uniform(size=(100, 3))
    max_bin_by_feature = rng.integers(low=3, high=30, size=X.shape[1])
    ds = lgb.Dataset(X, params={"max_bin_by_feature": max_bin_by_feature}).construct()
    actual_num_bins = [ds.feature_num_bin(i) for i in range(X.shape[1])]
    np.testing.assert_equal(actual_num_bins, max_bin_by_feature)


def test_set_leaf_output():
    X, y = load_breast_cancer(return_X_y=True)
    ds = lgb.Dataset(X, y)
    bst = lgb.Booster({"num_leaves": 2}, ds)
    bst.update()
    y_pred = bst.predict(X)
    for leaf_id in range(2):
        leaf_output = bst.get_leaf_output(tree_id=0, leaf_id=leaf_id)
        bst.set_leaf_output(tree_id=0, leaf_id=leaf_id, value=leaf_output + 1)
    np.testing.assert_allclose(bst.predict(X), y_pred + 1)


def test_feature_names_are_set_correctly_when_no_feature_names_passed_into_Dataset(rng):
    ds = lgb.Dataset(
        data=rng.standard_normal(size=(100, 3)),
    )
    assert ds.construct().feature_name == ["Column_0", "Column_1", "Column_2"]


def test_set_feature_name_updates_has_non_default_feature_names(rng):
    ds = lgb.Dataset(data=rng.standard_normal(size=(100, 3)), label=rng.integers(0, 2, size=100))
    assert ds._has_non_default_feature_names is False
    ds.construct()
    assert ds._has_non_default_feature_names is False
    assert ds.get_feature_name() == ["Column_0", "Column_1", "Column_2"]
    ds.set_feature_name(["a", "b", "c"])
    assert ds._has_non_default_feature_names is True
    assert ds.get_feature_name() == ["a", "b", "c"]


# NOTE: this intentionally contains values where num_leaves <, ==, and > (max_depth^2)
@pytest.mark.parametrize(("max_depth", "num_leaves"), [(-1, 3), (-1, 50), (5, 3), (5, 31), (5, 32), (8, 3), (8, 31)])
def test_max_depth_warning_is_not_raised_if_num_leaves_is_also_provided(capsys, num_leaves, max_depth):
    X, y = make_blobs(n_samples=1_000, n_features=1, centers=2)
    lgb.Booster(
        params={
            "objective": "binary",
            "max_depth": max_depth,
            "num_leaves": num_leaves,
            "num_iterations": 1,
            "verbose": 0,
        },
        train_set=lgb.Dataset(X, label=y),
    )
    assert "Provided parameters constrain tree depth" not in capsys.readouterr().out


# NOTE: max_depth < 5 is significant here because the default for num_leaves=31. With max_depth=5,
#       a full depth-wise tree would have 2^5 = 32 leaves.
@pytest.mark.parametrize("max_depth", [1, 2, 3, 4])
def test_max_depth_warning_is_not_raised_if_max_depth_gt_1_and_lt_5_and_num_leaves_omitted(capsys, max_depth):
    X, y = make_blobs(n_samples=1_000, n_features=1, centers=2)
    lgb.Booster(
        params={
            "objective": "binary",
            "max_depth": max_depth,
            "num_iterations": 1,
            "verbose": 0,
        },
        train_set=lgb.Dataset(X, label=y),
    )
    assert "Provided parameters constrain tree depth" not in capsys.readouterr().out


@pytest.mark.parametrize("max_depth", [5, 6, 7, 8, 9])
def test_max_depth_warning_is_raised_if_max_depth_gte_5_and_num_leaves_omitted(capsys, max_depth):
    X, y = make_blobs(n_samples=1_000, n_features=1, centers=2)
    lgb.Booster(
        params={
            "objective": "binary",
            "max_depth": max_depth,
            "num_iterations": 1,
            "verbose": 0,
        },
        train_set=lgb.Dataset(X, label=y),
    )
    expected_warning = (
        f"[Falcata] [Warning] Provided parameters constrain tree depth (max_depth={max_depth}) without explicitly "
        f"setting 'num_leaves'. This can lead to underfitting. To resolve this warning, pass 'num_leaves' (<={2**max_depth}) "
        "in params. Alternatively, pass (max_depth=-1) and just use 'num_leaves' to constrain model complexity."
    )
    assert expected_warning in capsys.readouterr().out


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("dtype", ["float32", "int8", "int64"])
def test_no_copy_in_dataset_from_numpy_2d(rng, order, dtype):
    X = rng.random(size=(100, 3))
    X = np.require(X, dtype=dtype, requirements=order)
    X1d, layout = lgb.basic._np2d_to_np1d(X)
    if order == "F":
        assert layout == lgb.basic._C_API_IS_COL_MAJOR
    else:
        assert layout == lgb.basic._C_API_IS_ROW_MAJOR
    if dtype in ("float32", "int8"):
        assert np.shares_memory(X, X1d)
    else:
        # makes a copy
        assert not np.shares_memory(X, X1d)


def test_c_float_array_accepts_int8():
    data = np.array([0, 1, 2, 3, 4], dtype=np.int8)
    _, type_data, holder = lgb.basic._c_float_array(data)
    assert type_data == lgb.basic._C_API_DTYPE_INT8
    # int8 input is forwarded without a float conversion
    assert holder.dtype == np.int8
    assert np.shares_memory(data, holder)


@pytest.mark.parametrize("dtype", [np.int16])
def test_c_float_array_accepts_int16(dtype):
    data = np.array([0, 1, 2], dtype=dtype)
    ptr_data, type_data, holder = lgb.basic._c_float_array(data)
    assert type_data == lgb.basic._C_API_DTYPE_INT16
    assert holder.dtype == np.int16
    assert np.shares_memory(data, holder)


@pytest.mark.parametrize(
    ("dtype", "expected_type_data"),
    [
        (np.uint8, "_C_API_DTYPE_UINT8"),
        (np.uint16, "_C_API_DTYPE_UINT16"),
        (np.float16, "_C_API_DTYPE_FLOAT16"),
    ],
)
def test_c_float_array_accepts_small_dtypes(dtype, expected_type_data):
    data = np.array([0, 1, 2, 3, 4], dtype=dtype)
    _, type_data, holder = lgb.basic._c_float_array(data)
    assert type_data == getattr(lgb.basic, expected_type_data)
    # small dtypes are forwarded without a float conversion
    assert holder.dtype == dtype
    assert np.shares_memory(data, holder)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.uint64])
def test_c_float_array_rejects_unsupported_int_dtypes(dtype):
    data = np.array([0, 1, 2], dtype=dtype)
    # keep the match loose: the supported-dtype list in the message grows
    with pytest.raises(TypeError, match=r"Expected np\.float32, np\.float64"):
        lgb.basic._c_float_array(data)


def test_dataset_from_int8_matches_float32(rng, tmp_path):
    # values fit losslessly in both int8 and float32, so the resulting
    # binned datasets must be identical regardless of the input dtype
    X_int8 = rng.integers(low=0, high=5, size=(500, 4)).astype(np.int8)
    y = rng.integers(low=0, high=2, size=500).astype(np.float64)

    int8_path = tmp_path / "int8.txt"
    lgb.Dataset(X_int8, y)._dump_text(int8_path)

    float32_path = tmp_path / "float32.txt"
    lgb.Dataset(X_int8.astype(np.float32), y)._dump_text(float32_path)

    assert filecmp.cmp(int8_path, float32_path)


def test_equal_datasets_from_row_major_and_col_major_data(tmp_path):
    # row-major dataset
    X_row, y = make_blobs(n_samples=1_000, n_features=3, centers=2)
    assert X_row.flags["C_CONTIGUOUS"]
    assert not X_row.flags["F_CONTIGUOUS"]
    ds_row = lgb.Dataset(X_row, y)
    ds_row_path = tmp_path / "ds_row.txt"
    ds_row._dump_text(ds_row_path)

    # col-major dataset
    X_col = np.asfortranarray(X_row)
    assert X_col.flags["F_CONTIGUOUS"]
    assert not X_col.flags["C_CONTIGUOUS"]
    ds_col = lgb.Dataset(X_col, y)
    ds_col_path = tmp_path / "ds_col.txt"
    ds_col._dump_text(ds_col_path)

    # check datasets are equal
    assert filecmp.cmp(ds_row_path, ds_col_path)


def test_equal_datasets_from_one_and_several_matrices_w_different_layouts(rng, tmp_path):
    # several matrices
    mats = [np.require(rng.random(size=(100, 2)), requirements=order) for order in ("C", "F", "F", "C")]
    several_path = tmp_path / "several.txt"
    lgb.Dataset(mats)._dump_text(several_path)

    # one matrix
    mat = np.vstack(mats)
    one_path = tmp_path / "one.txt"
    lgb.Dataset(mat)._dump_text(one_path)

    assert filecmp.cmp(one_path, several_path)


@pytest.mark.parametrize(
    "field_name",
    [
        "group",
        "init_score",
        "position",
        "weight",
    ],
)
def test_set_field_none_removes_field(rng, field_name):
    X = rng.uniform(size=(10, 1))
    d = lgb.Dataset(X).construct()

    if field_name == "group":
        field = [5, 5]
        expected = np.array([0, 5, 10], dtype=np.int32)
    elif field_name == "position":
        field = [100, 20, 100, 10, 30, 10, 30, 10, 30, 30]
        expected = np.array([0, 1, 0, 2, 3, 2, 3, 2, 3, 3], dtype=np.int32)
    else:
        field = rng.uniform(size=10)
        expected = field.astype(np.float64 if field_name == "init_score" else np.float32)

    out = d.set_field(field_name, field)
    assert out is d

    np_assert_array_equal(d.get_field(field_name), expected, strict=True)

    d.set_field(field_name, None)
    assert d.get_field(field_name) is None


def test_booster_eval_adds_new_valid_dataset() -> None:
    X_train, X_test, y_train, y_test = train_test_split(
        *load_breast_cancer(return_X_y=True),
        test_size=0.1,
        random_state=42,
    )
    train_set = lgb.Dataset(X_train, label=y_train)
    valid_set = lgb.Dataset(X_test, label=y_test, reference=train_set)
    booster = lgb.Booster(
        params={
            "deterministic": True,
            "force_row_wise": True,
            "objective": "binary",
            "metric": ["auc", "binary_error"],
            "num_iterations": 2,
            "num_leaves": 3,
            "num_threads": 1,
            "seed": 708,
            "verbose": -1,
        },
        train_set=train_set,
    )
    assert booster._Booster__num_dataset == 1
    assert booster.valid_sets == []

    result = booster.eval(valid_set, name="test")

    assert booster._Booster__num_dataset == 2
    assert booster.valid_sets == [valid_set]
    assert len(result) == 2
    assert isinstance(result, list)

    # first metric - AUC
    dataset_name, metric_name, metric_value, maximize = result[0]
    assert dataset_name == "test"
    assert metric_name == "auc"
    assert metric_value >= 0.50
    assert maximize is True

    # second metric - binary error
    dataset_name, metric_name, metric_value, maximize = result[1]
    assert dataset_name == "test"
    assert metric_name == "binary_error"
    assert metric_value >= 0.40
    assert maximize is False


def test_refit_correctly_handles_categorical_features_in_params(rng) -> None:
    rng = np.random.default_rng()
    X = rng.integers(1, 10, size=(1_000, 3))
    y = rng.uniform(size=(X.shape[0],))

    # Dataset with 'categorical_feature" keyword arg
    dtrain = lgb.Dataset(X, label=y, categorical_feature=[0, 2])
    bst = lgb.train(
        params={
            "num_leaves": 7,
            "verbose": -1,
        },
        train_set=dtrain,
        num_boost_round=2,
    )

    # 'categorical_column' is correctly set in params
    assert bst.params["categorical_column"] == [0, 2]

    # refit() should not raise a warning
    X_new = rng.integers(1, 10, size=(10, 3))
    y_new = rng.uniform(size=(X_new.shape[0],))
    with warnings.catch_warnings() as w:
        warnings.simplefilter("always")
        bst.refit(X_new, y_new)
        if w:
            assert not any(
                re.search(r"has been found in .*params.* and will be ignored", str(warning.message)) for warning in w
            )

    # round-trip to and from a model string
    loaded_bst = lgb.Booster(model_str=bst.model_to_string())

    # that round-trip sets Booster.params to all model parameters, using the "main"
    # ones, not any aliases
    assert loaded_bst.params["categorical_feature"] == [0, 2]
    assert "categorical_column" not in loaded_bst.params

    # case 1: 'categorical_feature' keyword arg not passed
    # result: should succeed and not warn
    loaded_bst_new = loaded_bst.refit(X_new, y_new)
    assert loaded_bst_new.params["categorical_column"] == [0, 2]

    # case 2: 'categorical_feature' keyword arg passed, but identical to what's in params
    # result: should succeed and not warn
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        loaded_bst_new = loaded_bst.refit(X_new, y_new, categorical_feature=[0, 2])
        assert loaded_bst_new.params["categorical_column"] == [0, 2]
        if w:
            assert not any(
                re.search(r"has been found in .*params.* and will be ignored", str(warning.message)) for warning in w
            )

    # case 3: 'categorical_feature' keyword arg passed, different value
    # result: informative error
    with pytest.raises(
        lgb.basic.FalcataError,
        match=re.escape("Using refit() to change which columns are treated as categorical is not supported"),
    ):
        loaded_bst_new = loaded_bst.refit(X_new, y_new, categorical_feature=[0, 1])


def test_public_api_symbols_are_exposed():
    """Smoke test: the core public API must always be importable.

    falcata/__init__.py imports the sklearn and dask classes under
    ``try/except ImportError``, so if a submodule fails to import (e.g. a
    merge drops a symbol another module imports), those names are *silently*
    removed from the package. That previously surfaced only as a confusing
    ``test_sklearn`` collection error ("module 'falcata' has no attribute
    'FalcataModel'"). This test fails loudly and clearly instead.

    The sklearn estimators have compat shims and do not require scikit-learn,
    so they must be present regardless of which optional deps are installed.
    (Dask classes are intentionally excluded -- they legitimately require dask.)
    """
    for name in (
        "FalcataModel",
        "FalcataClassifier",
        "FalcataRegressor",
        "FalcataRanker",
        "Booster",
        "Dataset",
        "train",
        "cv",
        "register_logger",
    ):
        assert hasattr(lgb, name), (
            f"falcata.{name} is missing -- a submodule import likely failed "
            f"(check falcata/__init__.py's try/except ImportError blocks)"
        )


def test_tree_sizes_must_account_for_every_tree_in_the_text():
    """A tree_sizes= line lists every tree the model text carries.

    One listing fewer leaves the trailing blocks unread, and the model loads
    short in silence -- an EMPTY line lists none, so every prediction becomes
    the init score.
    """
    rng = np.random.default_rng(7)
    X = rng.standard_normal((300, 4))
    y = X[:, 0] + X[:, 1]
    bst = lgb.train(
        {"objective": "regression", "verbose": -1, "num_leaves": 7},
        lgb.Dataset(X, label=y),
        num_boost_round=5,
    )
    text = bst.model_to_string()
    head, _, tail = text.partition("tree_sizes=")
    sizes, rest = tail.split("\n", 1)

    with pytest.raises(lgb.basic.FalcataError, match="tree_sizes lists 0 tree"):
        lgb.Booster(model_str=f"{head}tree_sizes=\n{rest}")
    with pytest.raises(lgb.basic.FalcataError, match="tree_sizes lists 1 tree"):
        lgb.Booster(model_str=f"{head}tree_sizes={sizes.split(' ')[0]}\n{rest}")

    # removing the line entirely takes the scan-forward branch, which reads
    # every tree, so it stays a valid way to write the model
    assert lgb.Booster(model_str=head + rest).model_to_string() == text

    # a model that genuinely holds no trees writes the empty line itself and
    # must keep loading: "end of trees" follows it immediately
    empty = lgb.Booster(
        train_set=lgb.Dataset(X, label=y),
        params={"objective": "regression", "verbose": -1},
    )
    empty_text = empty.model_to_string()
    assert "\ntree_sizes=\n" in empty_text
    assert lgb.Booster(model_str=empty_text).num_trees() == 0


def _count_categorical_splits(node):
    if "split_index" not in node:
        return 0
    return (
        (node["decision_type"] == "==")
        + _count_categorical_splits(node["left_child"])
        + _count_categorical_splits(node["right_child"])
    )


def test_falb_round_trip_keeps_categorical_split_indices_above_255(rng):
    # The binary (FALB) model stores a categorical node's cat_threshold index in
    # the threshold-index array; its width must cover the largest such index,
    # not only the numeric thresholds. Pickle uses FALB by default.
    n_cat = 2000
    X = rng.integers(0, n_cat, size=(40_000, 3)).astype(np.float64)
    y = sum(rng.normal(size=n_cat)[X[:, j].astype(int)] for j in range(3))
    params = {
        "objective": "regression",
        "num_leaves": 600,
        "max_bin": 4000,
        "min_data_in_leaf": 1,
        "min_data_per_group": 1,
        "min_sum_hessian_in_leaf": 0,
        "cat_smooth": 0,
        "cat_l2": 0,
        "verbose": -1,
    }
    bst = lgb.train(params, lgb.Dataset(X, y, categorical_feature=[0, 1, 2]), num_boost_round=1)
    assert _count_categorical_splits(bst.dump_model()["tree_info"][0]["tree_structure"]) > 256
    restored = pickle.loads(pickle.dumps(bst))
    np_assert_array_equal(restored.predict(X), bst.predict(X), strict=True)


_LINEAR_LOADER_PARAMS = {
    "objective": "regression",
    "linear_tree": True,
    "num_leaves": 4,
    "min_data_in_leaf": 20,
    "deterministic": True,
    "num_threads": 4,
    "verbose": -1,
}


@pytest.mark.parametrize("two_round", [False, True])
def test_linear_tree_sparse_file_matches_numpy(tmp_path, rng_fixed_seed, two_round):
    # Features absent from a libsvm row are 0. The raw values kept for linear
    # trees must not inherit the previous row's value for absent features.
    n = 2_000
    X = rng_fixed_seed.uniform(1, 2, size=(n, 3))
    X[rng_fixed_seed.uniform(size=X.shape) < 0.5] = 0.0
    y = 3 * X[:, 0] - 2 * X[:, 1] + X[:, 2] + rng_fixed_seed.normal(scale=0.01, size=n)
    path = tmp_path / "sparse.svm"
    dump_svmlight_file(X, y, str(path), zero_based=True)
    expected = lgb.train(_LINEAR_LOADER_PARAMS, lgb.Dataset(X, y), num_boost_round=5).predict(X)
    params = {**_LINEAR_LOADER_PARAMS, "two_round": two_round}
    actual = lgb.train(params, lgb.Dataset(str(path)), num_boost_round=5).predict(X)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-9)


def _write_large_csv(path, X, y):
    # two_round loading streams the file in 16 MiB chunks; these tests need
    # more than one chunk so row indices must be offset by the chunk start.
    # Callers sample every row for binning so both loaders build identical bins.
    np.savetxt(path, np.column_stack([y, X]), delimiter=",", fmt="%.8f")
    assert path.stat().st_size > 16 * 1024 * 1024


def test_linear_tree_two_round_multichunk_file_matches_in_memory(tmp_path, rng_fixed_seed):
    n = 700_000
    X = rng_fixed_seed.uniform(size=(n, 2))
    y = 3 * X[:, 0] - 2 * X[:, 1]
    path = tmp_path / "dense.csv"
    _write_large_csv(path, X, y)
    preds = {}
    for two_round in (False, True):
        params = {**_LINEAR_LOADER_PARAMS, "two_round": two_round, "bin_construct_sample_cnt": n}
        preds[two_round] = lgb.train(params, lgb.Dataset(str(path)), num_boost_round=5).predict(X[:5_000])
    np.testing.assert_allclose(preds[True], preds[False], rtol=0, atol=1e-10)


def test_two_round_multichunk_file_pushes_zeros_at_the_right_rows(tmp_path, rng_fixed_seed):
    # Feature 0 is 1 in ~90% of rows, so its most-frequent bin is not its zero
    # bin and absent (zero) entries are pushed explicitly row by row.
    n = 700_000
    X = rng_fixed_seed.uniform(1, 2, size=(n, 2))
    u = rng_fixed_seed.uniform(size=n)
    X[:, 0] = np.where(u < 0.05, 0.0, np.where(u < 0.10, 2.0, 1.0))
    y = 3 * X[:, 0] - 2 * X[:, 1]
    path = tmp_path / "mostly_ones.svm"
    dump_svmlight_file(X, y, str(path), zero_based=True)
    assert path.stat().st_size > 16 * 1024 * 1024
    dumps = []
    for two_round in (False, True):
        params = {"two_round": two_round, "bin_construct_sample_cnt": n, "verbose": -1}
        dump = tmp_path / f"dump_two_round_{two_round}.txt"
        lgb.Dataset(str(path), params=params).construct()._dump_text(dump)
        dumps.append(dump)
    assert filecmp.cmp(*dumps, shallow=False)


def test_multiclass_init_score_file_is_parsed_exactly(tmp_path, rng):
    # Rows of a multi-column .init file are parsed in parallel; each thread
    # must use its own split buffer or rows read each other's values.
    n_rows, n_class = 50_000, 4
    X = rng.uniform(size=(n_rows, 3))
    y = rng.integers(0, n_class, size=n_rows)
    data_path = tmp_path / "train.csv"
    np.savetxt(data_path, np.column_stack([y, X]), delimiter=",", fmt="%.6f")
    init = np.arange(n_rows * n_class, dtype=np.float64).reshape(n_rows, n_class)
    np.savetxt(f"{data_path}.init", init, delimiter="\t", fmt="%d")
    for _ in range(5):
        ds = lgb.Dataset(
            str(data_path), params={"objective": "multiclass", "num_class": n_class, "num_threads": 16, "verbose": -1}
        ).construct()
        np_assert_array_equal(ds.get_field("init_score"), init, strict=True)


def test_import_succeeds_when_sklearn_module_is_unavailable():
    # The optional scikit-learn API (and its LGBM* aliases) must not take
    # `import falcata` down with it when falcata.sklearn cannot be imported.
    code = (
        "import sys\n"
        "sys.modules['falcata.sklearn'] = None\n"
        "import falcata\n"
        "assert callable(falcata.train)\n"
        "assert not hasattr(falcata, 'FalcataModel')\n"
        "assert not hasattr(falcata, 'LGBMModel')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_import_does_not_import_sklearn_until_sklearn_api_is_used():
    # Importing scikit-learn loads its bundled OpenMP runtime next to lib_falcata's, which slows
    # training (https://github.com/MechaFauna-ai/Falcata/issues/764), so 'import falcata' and the
    # core API must not import it; the scikit-learn estimators import it on first use.
    code = (
        "import sys\n"
        "import numpy as np\n"
        "import falcata\n"
        "assert 'sklearn' not in sys.modules\n"
        "assert 'falcata.sklearn' not in sys.modules and 'falcata.dask' not in sys.modules\n"
        "X = np.random.default_rng(0).standard_normal((200, 4))\n"
        "y = X[:, 0]\n"
        "params = {'objective': 'regression', 'verbose': -1}\n"
        "bst = falcata.train(params, falcata.Dataset(X, y), num_boost_round=2)\n"
        "falcata.cv(params, falcata.Dataset(X, y), num_boost_round=2, nfold=2, stratified=False)\n"
        "assert not falcata.plotting._is_falcata_model(bst)\n"
        "assert 'sklearn' not in sys.modules, 'the core API imported scikit-learn'\n"
        "from falcata import FalcataRegressor\n"
        "assert 'sklearn' in sys.modules\n"
        "assert FalcataRegressor.__module__ == 'falcata.sklearn'\n"
        "assert falcata.LGBMRegressor is FalcataRegressor is falcata.sklearn.FalcataRegressor\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_lazily_imported_names_resolve():
    code = (
        "import falcata\n"
        "import falcata.dask\n"
        "import falcata.sklearn\n"
        "names = set(dir(falcata))\n"
        "for name in falcata.__all__:\n"
        "    assert name in names, name\n"
        "    assert getattr(falcata, name) is not None, name\n"
        "assert {'sklearn', 'dask'} <= names\n"
        "assert falcata.DaskLGBMRegressor is falcata.DaskFalcataRegressor is falcata.dask.DaskFalcataRegressor\n"
        "assert falcata.LGBMModel is falcata.FalcataModel is falcata.sklearn.FalcataModel\n"
        "ns = {}\n"
        "exec('from falcata import *', ns)\n"
        "assert set(falcata.__all__) <= set(ns), set(falcata.__all__) - set(ns)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_star_import_needs_only_numpy():
    # numpy is the only required dependency: every submodule in __all__ has to import without the optional packages
    code = (
        "import sys\n"
        "blocked = ('scipy', 'pandas', 'sklearn', 'joblib', 'matplotlib', 'graphviz', 'pyarrow', 'polars', 'dask',\n"
        "           'distributed', 'cupy', 'torch', 'cffi', 'narwhals', 'llvmlite')\n"
        "for name in blocked:\n"
        "    sys.modules[name] = None\n"
        "ns = {}\n"
        "exec('from falcata import *', ns)\n"
        "import falcata\n"
        "assert set(falcata.__all__) <= set(ns), set(falcata.__all__) - set(ns)\n"
        "import falcata.select\n"
        "import numpy as np\n"
        "X = np.random.default_rng(0).normal(size=(50, 3))\n"
        "try:\n"
        "    falcata.select.boruta(X, X[:, 0], max_runs=1, n_estimators=2, device='cpu')\n"
        "except ImportError as err:\n"
        "    assert 'scipy' in str(err)\n"
        "else:\n"
        "    raise AssertionError('expected ImportError')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_lazy_sklearn_names_are_absent_when_falcata_sklearn_cannot_be_imported():
    code = (
        "import sys\n"
        "sys.modules['falcata.sklearn'] = None\n"
        "import falcata\n"
        "for name in ('FalcataRegressor', 'LGBMClassifier', 'DaskFalcataRegressor', 'sklearn', 'dask'):\n"
        "    assert not hasattr(falcata, name), name\n"
        "try:\n"
        "    from falcata import FalcataRegressor\n"
        "except ImportError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('expected ImportError')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("label", ["9.5", "9.649e-05", "250", "-12"])
@pytest.mark.parametrize("row", [0, 3])
def test_libsvm_label_only_row_does_not_add_features(tmp_path, label, row):
    # A row whose features are all zero is just its label; the column count
    # must come from the feature indices of the other rows only.
    lines = ["1.5 0:1.0 1:2.0 2:3.0", "0.5 0:2.0 2:1.0", "2.5 1:1.0 2:2.0", "3.5 0:3.0 1:1.0"] * 10
    lines.insert(row, label)
    path = tmp_path / "label_only.svm"
    path.write_text("\n".join(lines) + "\n")
    ds = lgb.Dataset(str(path), params={"min_data_in_bin": 1, "verbose": -1}).construct()
    assert ds.num_feature() == 3
    assert ds.num_data() == len(lines)


def test_booster_loaded_from_model_refuses_training_operations(rng):
    # a Booster loaded from a model has no training data, objective or training config: training, adding
    # validation data, resetting the training data and reading the training scores dereferenced null pointers
    X = rng.normal(size=(100, 3))
    y = X[:, 0]
    trained = lgb.train({"objective": "regression", "verbose": -1}, lgb.Dataset(X, y), num_boost_round=3)
    loaded = lgb.Booster(model_str=trained.model_to_string())
    lib = lgb.basic._LIB

    def last_error():
        return lib.FLC_GetLastError().decode()

    is_finished = ctypes.c_int(0)
    assert lib.FLC_BoosterUpdateOneIter(loaded._handle, ctypes.byref(is_finished)) == -1
    assert "has no training data" in last_error()
    grad = np.zeros(100, dtype=np.float32)
    grad_ptr = grad.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    assert lib.FLC_BoosterUpdateOneIterCustom(loaded._handle, grad_ptr, grad_ptr, ctypes.byref(is_finished)) == -1
    assert "has no training data" in last_error()
    out_len = ctypes.c_int64(0)
    assert lib.FLC_BoosterGetNumPredict(loaded._handle, 0, ctypes.byref(out_len)) == -1
    assert "has no training data" in last_error()
    out = np.zeros(100)
    assert (
        lib.FLC_BoosterGetPredict(
            loaded._handle, 0, ctypes.byref(out_len), out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        )
        == -1
    )
    data = lgb.Dataset(X, y).construct()
    assert lib.FLC_BoosterAddValidData(loaded._handle, data._handle) == -1
    assert "has no training data" in last_error()
    assert lib.FLC_BoosterResetTrainingData(loaded._handle, data._handle) == -1
    assert "has no training data" in last_error()
    np.testing.assert_allclose(loaded.predict(X), trained.predict(X))


def test_booster_merge_rejects_incompatible_models(rng):
    # FLC_BoosterMerge appended the other model's trees whatever their shape: trees of a model with more features
    # read past the prediction buffer (heap-buffer-overflow), and trees of a model with another number of trees per
    # iteration were summed into the wrong outputs
    def train(X, y, **params):
        return lgb.train({"objective": "regression", "verbose": -1, **params}, lgb.Dataset(X, y), num_boost_round=2)

    X2 = rng.normal(size=(200, 2))
    base = train(X2, X2[:, 0])
    expected = base.predict(X2)

    def merge(other):
        return lgb.basic._LIB.FLC_BoosterMerge(base._handle, other._handle)

    X8 = rng.normal(size=(200, 8))
    assert merge(train(X8, X8[:, 7])) == -1
    assert "with 8 features into one with 2" in lgb.basic._LIB.FLC_GetLastError().decode()
    multiclass = train(X2, rng.integers(0, 3, size=200), objective="multiclass", num_class=3)
    assert merge(multiclass) == -1
    assert "3 trees per iteration into one with 1" in lgb.basic._LIB.FLC_GetLastError().decode()
    np.testing.assert_allclose(base.predict(X2), expected)

    # a compatible model (here one using fewer features) still merges
    X1 = X2[:, :1]
    narrower = train(X1, X1[:, 0])
    assert merge(narrower) == 0
    np.testing.assert_allclose(base.predict(X2), expected + narrower.predict(X1))


def test_columnar_pandas_dataset_and_predict_bit_parity(rng):
    pd = pytest.importorskip("pandas")
    nrow = 700
    f32 = rng.standard_normal(nrow).astype(np.float32)
    f32[::17] = np.nan
    f64 = rng.standard_normal(nrow).astype(np.float64)
    f64[::23] = 1e-40
    f16 = rng.uniform(-4.0, 4.0, size=nrow).astype(np.float16)
    be_f32 = rng.standard_normal(nrow).astype(">f4")
    cat_unord_codes = rng.integers(-1, 10, size=nrow, dtype=np.int8)
    cat_ord_codes = rng.integers(-1, 5, size=nrow, dtype=np.int8)
    cat_hi_codes = rng.integers(-1, 160, size=nrow, dtype=np.int16)

    df = pd.DataFrame(
        {
            "f32": f32,
            "f64": f64,
            "f16": f16,
            "be_f32": be_f32,
            "i8": rng.integers(-50, 50, size=nrow, dtype=np.int8),
            "i16": rng.integers(-500, 500, size=nrow, dtype=np.int16),
            "i32": rng.integers(-50000, 50000, size=nrow, dtype=np.int32),
            "i64": rng.integers(-1000000, 1000000, size=nrow, dtype=np.int64),
            "u8": rng.integers(0, 200, size=nrow, dtype=np.uint8),
            "u16": rng.integers(0, 4000, size=nrow, dtype=np.uint16),
            "u32": rng.integers(0, 50000, size=nrow, dtype=np.uint32),
            "u64": rng.integers(0, 50000, size=nrow, dtype=np.uint64),
            "b": rng.integers(0, 2, size=nrow, dtype=np.bool_),
            "cat_unord": pd.Categorical.from_codes(cat_unord_codes, [f"u{k}" for k in range(10)], ordered=False),
            "cat_ord": pd.Categorical.from_codes(cat_ord_codes, [f"o{k}" for k in range(5)], ordered=True),
            "cat_hi": pd.Categorical.from_codes(cat_hi_codes, [f"h{k}" for k in range(160)], ordered=False),
            "ni64": pd.arrays.IntegerArray(rng.integers(-100, 100, size=nrow, dtype=np.int64), rng.random(nrow) < 0.1),
            "nf32": pd.arrays.FloatingArray(rng.standard_normal(nrow).astype(np.float32), rng.random(nrow) < 0.1),
            "nbool": pd.arrays.BooleanArray(rng.integers(0, 2, size=nrow, dtype=np.bool_), rng.random(nrow) < 0.1),
            "sp_f32": pd.arrays.SparseArray(
                np.where(rng.random(nrow) < 0.2, rng.standard_normal(nrow).astype(np.float32), 0.0)
            ),
        }
    )
    y = (np.nan_to_num(f32) + 0.5 * f64 + 0.05 * df["i8"].to_numpy()).astype(np.float32)

    # Snapshot original categorical columns to confirm zero mutation
    orig_unord = df["cat_unord"].copy()

    # Build reference via explicit _data_from_pandas dense numpy array
    ref_arr, ref_fnames, ref_cats, ref_pd_cats = lgb.basic._data_from_pandas(
        data=df, feature_name="auto", categorical_feature="auto", pandas_categorical=None
    )

    for extra_params in (
        {"objective": "regression"},
        {"objective": "regression", "linear_tree": True},
        {"objective": "regression", "zero_as_missing": True},
        {"objective": "multiclass", "num_class": 3},
    ):
        params = {
            "num_leaves": 15,
            "min_data_in_leaf": 5,
            "min_data_in_bin": 1,
            "learning_rate": 0.1,
            "num_threads": 2,
            "verbosity": -1,
            "seed": 42,
            **extra_params,
        }
        y_use = (np.arange(nrow) % 3).astype(np.float32) if extra_params["objective"] == "multiclass" else y

        ds_col = lgb.Dataset(df, label=y_use, params=params).construct()
        ds_ref = lgb.Dataset(
            ref_arr, label=y_use, feature_name=ref_fnames, categorical_feature=ref_cats, params=params
        ).construct()
        assert ds_col.pandas_categorical == ref_pd_cats
        assert ds_col.get_feature_name() == ds_ref.get_feature_name()

        bst_col = lgb.train(params, ds_col, num_boost_round=6)
        bst_ref = lgb.train(params, ds_ref, num_boost_round=6)
        bst_ref.pandas_categorical = ref_pd_cats
        assert bst_col.model_to_string() == bst_ref.model_to_string()

        # Predict on normal, strided, reversed, single-row, and remapped/unseen categorical DataFrames
        df_remapped = df.iloc[:40].copy()
        df_remapped["cat_unord"] = pd.Categorical(
            ["u9", "unseen_cat"] * 20, categories=["unseen_cat", "u9", "u0"], ordered=False
        )
        for sub_df in (df, df.iloc[::2], df.iloc[::-1], df.iloc[:1], df.iloc[:3], df_remapped):
            sub_arr = lgb.basic._data_from_pandas(
                data=sub_df, feature_name=[], categorical_feature=[], pandas_categorical=ref_pd_cats
            )[0]
            np.testing.assert_array_equal(
                bst_col.predict(sub_df, validate_features=True, num_threads=2),
                bst_ref.predict(sub_arr, num_threads=2),
            )
            np.testing.assert_array_equal(
                bst_col.predict(sub_df, raw_score=True, num_threads=2),
                bst_ref.predict(sub_arr, raw_score=True, num_threads=2),
            )
            np.testing.assert_array_equal(
                bst_col.predict(sub_df, pred_leaf=True, num_threads=2),
                bst_ref.predict(sub_arr, pred_leaf=True, num_threads=2),
            )
            if len(sub_df) <= 50 and not extra_params.get("linear_tree"):
                np.testing.assert_array_equal(
                    bst_col.predict(sub_df, pred_contrib=True, num_threads=2),
                    bst_ref.predict(sub_arr, pred_contrib=True, num_threads=2),
                )

    # Continued training with init_model on mixed-dtype DataFrame
    cont_params = {"objective": "regression", "num_leaves": 15, "min_data_in_leaf": 5, "verbosity": -1, "seed": 7}
    base_col = lgb.train(cont_params, lgb.Dataset(df, label=y), num_boost_round=3)
    cont_col = lgb.train(cont_params, lgb.Dataset(df, label=y), num_boost_round=3, init_model=base_col)
    base_ref = lgb.train(
        cont_params,
        lgb.Dataset(ref_arr, label=y, feature_name=ref_fnames, categorical_feature=ref_cats),
        num_boost_round=3,
    )
    cont_ref = lgb.train(
        cont_params,
        lgb.Dataset(ref_arr, label=y, feature_name=ref_fnames, categorical_feature=ref_cats),
        num_boost_round=3,
        init_model=base_ref,
    )
    cont_ref.pandas_categorical = ref_pd_cats
    assert cont_col.model_to_string() == cont_ref.model_to_string()

    # Original DataFrame was not mutated
    pd.testing.assert_series_equal(df["cat_unord"], orig_unord)


def test_columnar_pandas_free_raw_data_subset_and_add_features(rng):
    pd = pytest.importorskip("pandas")
    df1 = pd.DataFrame(
        {
            "a": rng.standard_normal(100).astype(np.float32),
            "c": pd.Categorical(rng.choice(["x", "y", "z"], size=100)),
            "ni": pd.array(rng.integers(0, 10, size=100), dtype="Int64"),
        }
    )
    df2 = pd.DataFrame({"b": rng.integers(0, 5, size=100, dtype=np.int32)})
    y = rng.standard_normal(100).astype(np.float32)

    ds1 = lgb.Dataset(df1, label=y, free_raw_data=False).construct()
    assert isinstance(ds1.get_data(), pd.DataFrame)
    pd.testing.assert_frame_equal(ds1.get_data(), df1)

    sub = ds1.subset(list(range(0, 50, 2))).construct()
    assert isinstance(sub.get_data(), pd.DataFrame)
    assert len(sub.get_data()) == 25

    ds2 = lgb.Dataset(df2, label=y, free_raw_data=False).construct()
    ds1.add_features_from(ds2)
    assert ds1.num_feature() == 4
    assert isinstance(ds1.get_data(), pd.DataFrame)
    assert ds1.get_data().shape == (100, 4)


def test_columnar_pandas_error_parity(rng):
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(
        {
            "f32": rng.standard_normal(50).astype(np.float32),
            "cat": pd.Categorical(rng.choice(["a", "b"], size=50)),
        }
    )
    y = rng.standard_normal(50).astype(np.float32)
    ds = lgb.Dataset(df, label=y).construct()
    bst = lgb.train({"objective": "regression", "verbosity": -1}, ds, num_boost_round=2)

    # Mismatched categorical count on validation Dataset and predict
    df_nocat = pd.DataFrame({"f32": rng.standard_normal(20).astype(np.float32), "i32": np.arange(20, dtype=np.int32)})
    with pytest.raises(ValueError, match="categorical_feature do not match"):
        lgb.Dataset(df_nocat, label=y[:20], reference=ds).construct()
    with pytest.raises(ValueError, match="categorical_feature do not match"):
        bst.predict(df_nocat)

    # Bad dtypes raise exact ValueError
    for bad_col in (
        ["s"] * 20,
        pd.date_range("2020-01-01", periods=20),
        pd.to_timedelta(np.arange(20), unit="s"),
        np.arange(20) + 1j,
    ):
        df_bad = pd.DataFrame(
            {
                "f32": np.arange(20, dtype=np.float32),
                "cat": pd.Categorical(["a", "b"] * 10),
                "bad": bad_col,
            }
        )
        with pytest.raises(ValueError, match="pandas dtypes must be int, float or bool"):
            lgb.Dataset(df_bad, label=y[:20]).construct()
        with pytest.raises(ValueError, match="pandas dtypes must be int, float or bool"):
            bst.predict(df_bad)

    # validate_features catches mismatched column names before columnar extraction
    df_wrong_names = df.rename(columns={"f32": "wrong_name"})
    with pytest.raises(lgb.basic.FalcataError, match="Expected 'f32' at position 0"):
        bst.predict(df_wrong_names, validate_features=True)


def test_columnar_pandas_dtype_aliases(rng):
    pd = pytest.importorskip("pandas")
    nrow = 200
    # np.longlong ("q"), np.ulonglong ("Q"), np.intc, np.uintc can be distinct scalar classes
    # from np.int64/np.uint64/np.int32/np.uint32 depending on platform and NumPy version.
    df = pd.DataFrame(
        {
            "ll": rng.integers(-1000, 1000, size=nrow).astype(np.dtype("q")),
            "ull": rng.integers(0, 1000, size=nrow).astype(np.dtype("Q")),
            "ic": rng.integers(-500, 500, size=nrow).astype(np.intc),
            "uic": rng.integers(0, 500, size=nrow).astype(np.uintc),
            "f32": rng.standard_normal(nrow).astype(np.float32),
            "cat": pd.Categorical(rng.choice(["a", "b", "c"], size=nrow)),
        },
        copy=False,
    )
    y = (0.01 * df["ll"].to_numpy() + 0.005 * df["ull"].to_numpy() + df["f32"].to_numpy()).astype(np.float32)

    assert lgb.basic._should_use_pandas_columnar(df)
    ref_arr, ref_fnames, ref_cats, ref_pd_cats = lgb.basic._data_from_pandas(
        data=df, feature_name="auto", categorical_feature="auto", pandas_categorical=None
    )
    params = {
        "objective": "regression",
        "num_leaves": 11,
        "min_data_in_leaf": 3,
        "min_data_in_bin": 1,
        "num_threads": 2,
        "verbosity": -1,
        "seed": 11,
    }
    bst_col = lgb.train(params, lgb.Dataset(df, label=y, params=params), num_boost_round=5)
    bst_ref = lgb.train(
        params,
        lgb.Dataset(ref_arr, label=y, feature_name=ref_fnames, categorical_feature=ref_cats, params=params),
        num_boost_round=5,
    )
    bst_ref.pandas_categorical = ref_pd_cats
    assert bst_col.model_to_string() == bst_ref.model_to_string()
    np.testing.assert_array_equal(bst_col.predict(df, num_threads=2), bst_ref.predict(ref_arr, num_threads=2))

    # Also test a single-block np.longlong DataFrame (which takes the columnar path).
    df_ll = pd.DataFrame({"ll": rng.integers(-1000, 1000, size=nrow).astype(np.longlong)}, copy=False)
    assert lgb.basic._should_use_pandas_columnar(df_ll)
    bst_ll = lgb.train(params, lgb.Dataset(df_ll, label=y, params=params), num_boost_round=3)
    bst_ll_ref = lgb.train(
        params,
        lgb.Dataset(df_ll.to_numpy(dtype=np.float64), label=y, feature_name=["ll"], params=params),
        num_boost_round=3,
    )
    bst_ll_ref.pandas_categorical = []
    assert bst_ll.model_to_string() == bst_ll_ref.model_to_string()
    np.testing.assert_array_equal(
        bst_ll.predict(df_ll, num_threads=2),
        bst_ll_ref.predict(df_ll.to_numpy(dtype=np.float64), num_threads=2),
    )


def test_columnar_pandas_unaligned_buffers(rng):
    pd = pytest.importorskip("pandas")
    nrow = 200
    raw_f64 = bytearray(nrow * 8 + 1)
    raw_f32 = bytearray(nrow * 4 + 1)
    raw_i64 = bytearray(nrow * 8 + 1)
    raw_u32 = bytearray(nrow * 4 + 1)

    u_f64 = np.frombuffer(raw_f64, dtype=np.float64, count=nrow, offset=1)
    u_f32 = np.frombuffer(raw_f32, dtype=np.float32, count=nrow, offset=1)
    u_i64 = np.frombuffer(raw_i64, dtype=np.int64, count=nrow, offset=1)
    u_u32 = np.frombuffer(raw_u32, dtype=np.uint32, count=nrow, offset=1)

    u_f64[:] = rng.standard_normal(nrow)
    u_f64[::19] = np.nan
    u_f32[:] = rng.standard_normal(nrow).astype(np.float32)
    u_i64[:] = rng.integers(-1000, 1000, size=nrow, dtype=np.int64)
    u_u32[:] = rng.integers(0, 1000, size=nrow, dtype=np.uint32)

    assert u_f64.ctypes.data % 8 != 0
    assert u_f32.ctypes.data % 4 != 0
    assert u_i64.ctypes.data % 8 != 0
    assert u_u32.ctypes.data % 4 != 0

    df_unaligned = pd.DataFrame(
        {"f64": u_f64, "f32": u_f32, "i64": u_i64, "u32": u_u32},
        copy=False,
    )
    assert lgb.basic._should_use_pandas_columnar(df_unaligned)
    col_table = lgb.basic._columns_from_pandas(
        data=df_unaligned, feature_name="auto", categorical_feature="auto", pandas_categorical=None
    )[0]
    assert int(col_table.data_ptrs[0]) % 8 != 0
    assert int(col_table.data_ptrs[1]) % 4 != 0
    assert int(col_table.data_ptrs[2]) % 8 != 0
    assert int(col_table.data_ptrs[3]) % 4 != 0

    y = (np.nan_to_num(u_f64) + u_f32 + 0.01 * u_i64).astype(np.float32)
    ref_arr = lgb.basic._data_from_pandas(
        data=df_unaligned, feature_name="auto", categorical_feature="auto", pandas_categorical=None
    )[0]

    params = {
        "objective": "regression",
        "num_leaves": 11,
        "min_data_in_leaf": 3,
        "min_data_in_bin": 1,
        "num_threads": 2,
        "verbosity": -1,
        "seed": 13,
    }
    bst_col = lgb.train(params, lgb.Dataset(df_unaligned, label=y, params=params), num_boost_round=5)
    bst_ref = lgb.train(
        params,
        lgb.Dataset(ref_arr, label=y, feature_name=["f64", "f32", "i64", "u32"], params=params),
        num_boost_round=5,
    )
    bst_ref.pandas_categorical = []
    assert bst_col.model_to_string() == bst_ref.model_to_string()
    np.testing.assert_array_equal(
        bst_col.predict(df_unaligned, num_threads=2),
        bst_ref.predict(ref_arr, num_threads=2),
    )
    np.testing.assert_array_equal(
        bst_col.predict(df_unaligned, pred_leaf=True, num_threads=2),
        bst_ref.predict(ref_arr, pred_leaf=True, num_threads=2),
    )
    np.testing.assert_array_equal(
        bst_col.predict(df_unaligned, pred_contrib=True, num_threads=2),
        bst_ref.predict(ref_arr, pred_contrib=True, num_threads=2),
    )


@pytest.mark.parametrize(
    "dtype", [np.float16, np.float32, np.float64, np.int8, np.int16, np.uint8, np.uint16, np.int32]
)
@pytest.mark.parametrize("order", ["C", "F"])
def test_list_of_chunks_makes_the_same_dataset_as_one_array(tmp_path, dtype, order):
    data = np.random.default_rng(0).integers(0, 100, size=(300, 4)).astype(dtype)
    chunks = [np.array(chunk, order=order) for chunk in (data[:100], data[100:])]
    dumps = []
    for i, source in enumerate((data, chunks)):
        path = tmp_path / f"{i}.txt"
        lgb.Dataset(source, params={"verbose": -1}).construct()._dump_text(path)
        dumps.append(path.read_text())
    assert dumps[0] == dumps[1]


@pytest.mark.parametrize("subset", [False, True])
@pytest.mark.parametrize("reuse", ["num_data", "set_field", "train"])
def test_dataset_can_be_used_after_a_failed_construction(rng, reuse, subset):
    X = rng.random((300, 3))
    data = lgb.Dataset(X, label=X[:, 0], params={"device_type": "cpu", "verbose": -1}, free_raw_data=False)
    if subset:
        data = data.subset(list(range(200)))
    good_params = data.params
    data.params = {**good_params, "learning_rate": -1.0}
    with pytest.raises(lgb.basic.FalcataError, match="learning_rate"):
        data.construct()
    assert data._handle is None  # the next use crashed on a NULL handle
    if reuse == "set_field":
        with pytest.raises(Exception, match="before construct"):
            data.set_field("weight", np.ones(200 if subset else 300))
    data.params = good_params
    if reuse == "train":
        assert lgb.train(good_params, data, num_boost_round=2).num_trees() == 2
    assert data.construct().num_data() == (200 if subset else 300)


@pytest.mark.parametrize("free_raw_data", [False, True])
@pytest.mark.parametrize(
    "bad_field",
    [
        "label",
        "weight",
        "init_score",
        "offset",
        "exposure",
        "group",
        "position",
        "era",
        "label_upper_bound",
        "constraint_group",
        "feature_name",
    ],
)
def test_dataset_failed_field_construct_retries_and_recovers(rng, free_raw_data, bad_field):
    n = 200
    X = rng.random((n, 3))
    y = 10.0 + X[:, 0]
    params = {"objective": "regression", "device_type": "cpu", "verbosity": -1}

    good_values = {
        "label": y,
        "weight": np.linspace(0.5, 2.5, n),
        "init_score": np.full(n, 0.25),
        "offset": np.full(n, 0.1),
        "exposure": np.full(n, 2.0),
        "group": [100, 100],
        "position": np.arange(n, dtype=np.int32) % 5,
        "era": np.arange(n, dtype=np.int32) % 4,
        "label_upper_bound": y + 5.0,
        "constraint_group": np.arange(n, dtype=np.int32) % 2,
        "feature_name": ["a", "b", "c"],
    }
    bad_values = {
        "label": y[: n - 1],
        "weight": np.full(n - 1, 2.0),
        "init_score": np.ones(n - 1),
        "offset": np.ones(n - 1),
        "exposure": np.full(n - 1, 2.0),
        "group": [100, n - 101],
        "position": np.arange(n - 1, dtype=np.int32),
        "era": np.arange(n - 1, dtype=np.int32),
        "label_upper_bound": np.full(n - 1, 20.0),
        "constraint_group": np.arange(n - 1, dtype=np.int32) % 2,
        "feature_name": ["a", "b"],
    }

    kwargs = {"label": y, "params": params, "free_raw_data": free_raw_data}
    kwargs[bad_field] = bad_values[bad_field]
    expected_exc = ValueError if bad_field == "feature_name" else lgb.basic.FalcataError

    data = lgb.Dataset(X, **kwargs)
    for _ in range(2):
        with pytest.raises(expected_exc):
            lgb.train(params, data, num_boost_round=5)
        assert data._handle is None
        assert data.data is not None

    # Original label must still be intact even when a later field failed.
    if bad_field != "label":
        assert data.label is y

    # Fixing the bad field allows construction and training to match a fresh Dataset bit-for-bit.
    getattr(data, f"set_{bad_field}")(good_values[bad_field])
    recovered = lgb.train(params, data, num_boost_round=5)
    fresh_kwargs = {"label": y, "params": params, "free_raw_data": free_raw_data}
    fresh_kwargs[bad_field] = good_values[bad_field]
    fresh = lgb.train(params, lgb.Dataset(X, **fresh_kwargs), num_boost_round=5)
    np.testing.assert_array_equal(recovered.predict(X), fresh.predict(X))
    if free_raw_data:
        assert data.data is None


@pytest.mark.parametrize("free_raw_data", [False, True])
@pytest.mark.parametrize(
    "bad_field",
    ["weight", "group", "position", "era", "label_upper_bound", "constraint_group"],
)
def test_dataset_subset_failed_field_retries_and_recovers(rng, free_raw_data, bad_field):
    n = 200
    m = 100
    X = rng.random((n, 3))
    y = 10.0 + X[:, 0]
    params = {"objective": "regression", "device_type": "cpu", "verbosity": -1}
    parent = lgb.Dataset(X, label=y, params=params, free_raw_data=free_raw_data).construct()

    good_values = {
        "weight": np.linspace(0.5, 2.5, m),
        "group": [50, 50],
        "position": np.arange(m, dtype=np.int32) % 4,
        "era": np.arange(m, dtype=np.int32) % 3,
        "label_upper_bound": y[:m] + 5.0,
        "constraint_group": np.arange(m, dtype=np.int32) % 2,
    }
    bad_values = {
        "weight": np.full(m - 1, 2.0),
        "group": [50, m - 51],
        "position": np.arange(m - 1, dtype=np.int32),
        "era": np.arange(m - 1, dtype=np.int32),
        "label_upper_bound": np.full(m - 1, 20.0),
        "constraint_group": np.arange(m - 1, dtype=np.int32) % 2,
    }

    sub = parent.subset(list(range(m)))
    getattr(sub, f"set_{bad_field}")(bad_values[bad_field])
    for _ in range(2):
        with pytest.raises(lgb.basic.FalcataError, match=r"differs|doesn't match"):
            lgb.train(params, sub, num_boost_round=5)
        assert sub._handle is None

    getattr(sub, f"set_{bad_field}")(good_values[bad_field])
    recovered = lgb.train(params, sub, num_boost_round=5)

    fresh_sub = parent.subset(list(range(m)))
    getattr(fresh_sub, f"set_{bad_field}")(good_values[bad_field])
    fresh = lgb.train(params, fresh_sub, num_boost_round=5)
    np.testing.assert_array_equal(recovered.predict(X), fresh.predict(X))


def test_dataset_create_valid_and_post_construct_setters_exception_safety(rng):
    n = 120
    X = rng.random((n, 3))
    y = 5.0 + X[:, 0]
    w = np.linspace(0.5, 2.0, n, dtype=np.float32)
    params = {"objective": "regression", "device_type": "cpu", "verbosity": -1}

    train_ds = lgb.Dataset(X, label=y, weight=w, params=params, free_raw_data=False).construct()
    valid_ds = train_ds.create_valid(X, label=y[: n - 1])
    for _ in range(2):
        with pytest.raises(lgb.basic.FalcataError, match="Length of labels"):
            valid_ds.construct()
        assert valid_ds._handle is None
    assert train_ds._handle is not None
    valid_ds.set_label(y)
    assert valid_ds.construct().num_data() == n

    # Failing set_* on an already-constructed Dataset must preserve previous Python & native fields.
    orig_label = train_ds.get_label().copy()
    orig_weight = train_ds.get_weight().copy()
    orig_names = list(train_ds.get_feature_name())
    with pytest.raises(lgb.basic.FalcataError, match="Length of labels"):
        train_ds.set_label(y[: n - 1])
    np.testing.assert_array_equal(train_ds.get_label(), orig_label)
    with pytest.raises(lgb.basic.FalcataError, match="Length of weights"):
        train_ds.set_weight(w[: n - 1])
    np.testing.assert_array_equal(train_ds.get_weight(), orig_weight)
    with pytest.raises(ValueError, match="Length of feature_name"):
        train_ds.set_feature_name(["only_one"])
    assert train_ds.get_feature_name() == orig_names


@pytest.mark.parametrize(
    ("initial", "key", "requested"),
    [(None, "label_column", 1), (None, "label_column", "name:a"), (None, "label", 1), (1, "label_column", 0)],
)
def test_file_label_column_guard_refuses_change_after_rebuild(tmp_path, initial, key, requested):
    path = tmp_path / "guard.csv"
    y = np.arange(200, dtype=np.float32)
    values = np.column_stack([y, y % 7, y % 3])
    np.savetxt(path, values, fmt="%d", delimiter=",", header="y,a,b", comments="")
    params = {"device_type": "cpu", "num_threads": 2, "verbosity": -1, "header": True}
    if initial is not None:
        params["label_column"] = initial
    data = lgb.Dataset(path, params=params, free_raw_data=False).construct()
    data.set_categorical_feature([1]).construct()
    before = lgb.train(params, data, 3).model_to_string()
    with pytest.warns(UserWarning, match="Cannot subset"):
        subset = data.subset(list(range(40))).construct()
    expected = values[:, initial or 0]
    with pytest.raises(lgb.basic.FalcataError, match="label_column.*new Dataset"):
        lgb.train({**params, key: requested}, data, 3)
    np.testing.assert_array_equal(data.construct().get_label(), expected)
    assert lgb.train(params, data, 3).model_to_string() == before
    with pytest.warns(UserWarning, match="Cannot subset"):
        subset._free_handle_to_rebuild().construct()
    np.testing.assert_array_equal(subset.get_field("label"), expected[:40])
    data._update_params({key: requested})
    with pytest.raises(lgb.basic.FalcataError, match="label_column.*new Dataset"):
        data.construct()
    np.testing.assert_array_equal(data.construct().get_field("label"), expected)


def test_file_label_column_guard_restores_empty_params(tmp_path):
    path = tmp_path / "labels.csv"
    y = np.arange(200)
    np.savetxt(path, np.column_stack([y, y % 7, y % 3]), fmt="%d", delimiter=",")
    data = lgb.Dataset(path, free_raw_data=False).construct()
    data._update_params({"label_column": 1})
    with pytest.raises(lgb.basic.FalcataError, match="label_column.*new Dataset"):
        data.construct()
    assert data.params == {}
    np.testing.assert_array_equal(data.construct().get_label(), y)


def test_file_label_column_guard_read_only(tmp_path):
    path = tmp_path / "labels.csv"
    y = np.arange(200)
    np.savetxt(path, np.column_stack([y, y % 7, y % 3]), fmt="%d", delimiter=",")
    data = lgb.Dataset(path, params={"label_column": 1, "device_type": "cpu"}).construct()
    with pytest.raises(lgb.basic.FalcataError, match="read-only"):
        data.set_field("_label_index", [0])
    np.testing.assert_array_equal(data.get_field("_label_index"), [1])


@pytest.mark.parametrize("operation", ["construct", "subset", "train"])
def test_file_label_column_guard_reordered_file_retry_preserves_params(tmp_path, operation):
    path = tmp_path / "guard.csv"
    y = np.arange(200, dtype=np.float32)
    values = np.column_stack([y, y % 7, y % 3])
    np.savetxt(path, values, fmt="%d", delimiter=",", header="y,a,b", comments="")
    params = {"device_type": "cpu", "num_threads": 2, "header": True, "label_column": "name:y", "max_bin": 15}
    data = lgb.Dataset(path, params=params, free_raw_data=False).construct()
    np.savetxt(path, values[:, [1, 0, 2]], fmt="%d", delimiter=",", header="a,y,b", comments="")
    data.set_categorical_feature([1])
    target = data.subset(list(range(40))) if operation == "subset" else data
    rebuild = (lambda: lgb.train({}, data, 3)) if operation == "train" else target.construct
    with pytest.raises(lgb.basic.FalcataError, match="label_column.*new Dataset"):
        rebuild()
    assert target.params == params
    assert data.params == params
    data._reverse_update_params()
    assert data.params == params

    np.savetxt(path, values, fmt="%d", delimiter=",", header="y,a,b", comments="")
    np.testing.assert_array_equal(data.construct().get_label(), y)
    assert data.get_params()["max_bin"] == 15


@pytest.mark.parametrize("max_bin", [15, 63])
def test_file_label_column_guard_reference_refusal_preserves_params(tmp_path, max_bin):
    path = tmp_path / "guard.csv"
    y = np.arange(200)
    np.savetxt(path, np.column_stack([y, y % 7, y % 3]), fmt="%d", delimiter=",")
    params = {"device_type": "cpu", "num_threads": 2, "max_bin": 15, "label_column": 1}
    train = lgb.Dataset(path, params={**params, "label_column": 0}).construct()
    valid = lgb.Dataset(path, params=params, free_raw_data=False).construct()
    if max_bin != 15:
        lgb.train({**params, "max_bin": max_bin}, valid, 3)
    before = deepcopy(valid.params)
    assert before["max_bin"] == max_bin
    with (
        pytest.warns(UserWarning, match="Overriding the parameters"),
        pytest.raises(lgb.basic.FalcataError, match="label_column.*new Dataset"),
    ):
        valid.set_reference(train).construct()
    assert valid.params == before


@pytest.fixture(params=[False, True], ids=["in_memory", "two_round"])
def validation_files(request, tmp_path):
    train, valid = tmp_path / "train.csv", tmp_path / "valid.csv"
    y = np.arange(200, dtype=np.float32)
    values = np.column_stack([y, y % 7, y % 3])
    np.savetxt(train, values, fmt="%d", delimiter=",", header="y,a,b", comments="")
    np.savetxt(valid, values[:, [1, 0, 2]], fmt="%d", delimiter=",", header="a,y,b", comments="")
    params = {
        "device_type": "cpu",
        "num_threads": 2,
        "header": True,
        "label_column": "name:y",
        "two_round": request.param,
    }
    return train, valid, params, y


def test_file_label_column_guard_validation_matches_fresh(validation_files):
    train, valid, params, y = validation_files
    early = lgb.Dataset(valid, params=params, free_raw_data=False).construct()
    fresh = lgb.Dataset(valid, params=params)
    rebuilt = lgb.train(params, lgb.Dataset(train), 3, valid_sets=[early])
    expected = lgb.train(params, lgb.Dataset(train), 3, valid_sets=[fresh])
    for data in (early, fresh):
        np.testing.assert_array_equal(data.get_label(), y)
        np.testing.assert_array_equal(data.get_field("_label_index"), [1])
    assert rebuilt.best_score["valid_0"]["l2"] == pytest.approx(expected.best_score["valid_0"]["l2"])


@pytest.mark.parametrize("replace", [False, True], ids=["add_reference", "replace_reference"])
def test_file_label_column_guard_validation_refuses_changed_target(validation_files, replace):
    train, valid, params, y = validation_files
    numbered = {**params, "label_column": 0}
    reference = lgb.Dataset(train, params=params).construct() if replace else None
    data = lgb.Dataset(
        valid, reference=reference, params=params if replace else numbered, free_raw_data=False
    ).construct()
    np.testing.assert_array_equal(data.get_label(), y if replace else y % 7)
    before = deepcopy(data.params)
    other = lgb.Dataset(train, params=numbered if replace else params).construct()
    with (
        pytest.warns(UserWarning, match="Overriding the parameters"),
        pytest.raises(lgb.basic.FalcataError, match="label_column.*new Dataset"),
    ):
        data.set_reference(other).construct()
    assert data.params == before


def test_file_label_column_guard_validation_binary_cache(validation_files):
    train, valid, params, y = validation_files
    reference = lgb.Dataset(train, params=params).construct()
    data = lgb.Dataset(valid, reference=reference, params=params, free_raw_data=False).construct()
    cache = Path(f"{valid}.bin")
    data.save_binary(cache)
    data._free_handle_to_rebuild().construct()
    np.testing.assert_array_equal(data.get_field("label"), y)
    binary_first = lgb.Dataset(valid, reference=reference, params=params, free_raw_data=False).construct()
    np.testing.assert_array_equal(binary_first.get_field("_label_index"), [-1])
    cache.unlink()
    data._free_handle_to_rebuild().construct()
    np.testing.assert_array_equal(data.get_field("label"), y)
    # A dataset first loaded from the cache has no known text column to restore.
    with pytest.raises(lgb.basic.FalcataError, match="label_column.*new Dataset"):
        binary_first._free_handle_to_rebuild().construct()
    other = lgb.Dataset(train, params={**params, "label_column": 0}).construct()
    with (
        pytest.warns(UserWarning, match="Overriding the parameters"),
        pytest.raises(lgb.basic.FalcataError, match="label_column.*new Dataset"),
    ):
        data.set_reference(other).construct()
