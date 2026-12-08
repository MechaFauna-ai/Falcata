# coding: utf-8
"""Verify lazy scipy loading and direct Arrow PyCapsule Interface support without narwhals."""

import subprocess
import sys

import numpy as np
import pytest

import falcata as flc


def test_import_falcata_does_not_import_scipy_or_narwhals():
    code = (
        "import sys, falcata; "
        "assert 'scipy' not in sys.modules, 'scipy imported eagerly'; "
        "assert 'scipy.sparse' not in sys.modules, 'scipy.sparse imported eagerly'; "
        "assert 'narwhals' not in sys.modules, 'narwhals imported eagerly'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_arrow_recordbatch_array_and_custom_pycapsule_stream():
    pa = pytest.importorskip("pyarrow")
    rng = np.random.default_rng(7)
    X_np = rng.standard_normal((120, 4)).astype(np.float32)
    y_np = rng.standard_normal(120).astype(np.float32)

    rb = pa.record_batch({f"f{i}": pa.array(X_np[:, i]) for i in range(4)})
    y_arr = pa.array(y_np)
    w_ones = pa.array(np.ones(120, dtype=np.float32))

    ds_rb = flc.Dataset(rb, label=y_arr, weight=w_ones, free_raw_data=False).construct()
    assert ds_rb.get_weight() is None
    assert ds_rb.feature_name == ["f0", "f1", "f2", "f3"]
    assert ds_rb.subset([0, 5, 10]).construct().get_data().shape == (3, 4)

    bst = flc.train(
        {"objective": "regression", "verbosity": -1, "num_threads": 2, "seed": 1},
        ds_rb,
        num_boost_round=5,
    )
    preds_np = bst.predict(X_np)
    np.testing.assert_array_equal(bst.predict(rb), preds_np)

    # Custom object exposing only the Arrow PyCapsule C Stream protocol + shape + column_names
    class _CustomArrowTable:
        def __init__(self, table):
            self._table = table
            self.shape = table.shape
            self.column_names = table.column_names

        def __len__(self):
            return len(self._table)

        def __arrow_c_stream__(self, requested_schema=None):
            return self._table.__arrow_c_stream__(requested_schema=requested_schema)

    custom = _CustomArrowTable(pa.Table.from_batches([rb]))
    ds_custom = flc.Dataset(custom, label=y_arr, free_raw_data=False).construct()
    assert ds_custom.feature_name == ["f0", "f1", "f2", "f3"]
    np.testing.assert_array_equal(bst.predict(custom), preds_np)

    # Custom __arrow_c_stream__ object without .take() or __getitem__: subset().get_data() materializes via pyarrow
    subset_data = ds_custom.subset([0, 2]).construct().get_data()
    assert isinstance(subset_data, pa.Table)
    assert subset_data.shape == (2, 4)

    # Custom __arrow_c_array__-only exporter (non-PyArrow object)
    class _CustomArrowArray:
        def __init__(self, arr):
            self._arr = arr

        def __len__(self):
            return len(self._arr)

        def __arrow_c_array__(self, requested_schema=None):
            return self._arr.__arrow_c_array__(requested_schema=requested_schema)

    custom_label = _CustomArrowArray(y_arr)
    custom_weight = _CustomArrowArray(pa.array(np.full(120, 2.0, dtype=np.float32)))
    ds_custom_arr = flc.Dataset(rb, label=custom_label, weight=custom_weight).construct()
    np.testing.assert_array_equal(ds_custom_arr.get_label(), y_np)
    np.testing.assert_array_equal(ds_custom_arr.get_weight(), np.full(120, 2.0, dtype=np.float32))


def test_custom_arrow_stream_subset_warns_without_pyarrow(monkeypatch):
    pa = pytest.importorskip("pyarrow")
    rng = np.random.default_rng(17)
    tbl = pa.table({f"f{i}": pa.array(rng.standard_normal(20).astype(np.float32)) for i in range(3)})
    y_np = rng.standard_normal(20).astype(np.float32)

    class _StreamOnlyTable:
        def __init__(self, table):
            self._table = table
            self.shape = table.shape
            self.column_names = table.column_names

        def __len__(self):
            return len(self._table)

        def __arrow_c_stream__(self, requested_schema=None):
            return self._table.__arrow_c_stream__(requested_schema=requested_schema)

    raw = _StreamOnlyTable(tbl)
    ds = flc.Dataset(raw, label=y_np, free_raw_data=False).construct()
    monkeypatch.setattr("falcata.compat._pyarrow_available", lambda: False)
    with pytest.warns(UserWarning, match="Cannot subset _StreamOnlyTable type of raw data"):
        got = ds.subset([0, 2]).construct().get_data()
    assert got is raw

    class _ArrayOnly:
        def __len__(self):
            return 3

        def __arrow_c_array__(self, requested_schema=None):
            raise AssertionError("should not be called when pyarrow is unavailable")

    assert not flc.compat._is_arrow_series(_ArrayOnly())
    assert not flc.compat._is_arrow_object(_ArrayOnly())


def test_scipy_non_csr_csc_fallback_still_works():
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(11)
    X = rng.standard_normal((80, 5)).astype(np.float32)
    y = rng.standard_normal(80).astype(np.float32)
    coo = sp.coo_matrix(X)
    ds = flc.Dataset(coo, label=y, params={"verbosity": -1}).construct()
    bst = flc.train({"objective": "regression", "verbosity": -1, "num_threads": 2}, ds, num_boost_round=3)
    with pytest.warns(UserWarning, match="Converting data to scipy sparse matrix"):
        preds_coo = bst.predict(coo)
    np.testing.assert_allclose(preds_coo, bst.predict(X), rtol=1e-6, atol=1e-6)


def test_missing_scipy_error_message_is_clear(monkeypatch):
    rng = np.random.default_rng(19)
    X = rng.standard_normal((40, 3)).astype(np.float32)
    y = rng.standard_normal(40).astype(np.float32)
    bst = flc.train(
        {"objective": "regression", "verbosity": -1, "num_threads": 1},
        flc.Dataset(X, label=y),
        num_boost_round=2,
    )
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.sparse", None)

    with pytest.raises(TypeError, match="scipy is not installed for sparse conversion"):
        flc.Dataset(42, label=y).construct()
    with pytest.raises(TypeError, match="scipy is not installed for sparse conversion"):
        bst.predict(42)
