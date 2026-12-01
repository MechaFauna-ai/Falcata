# coding: utf-8
"""Bit-identical dataset serialization and model parity for CSR, CSC, CSV, and LibSVM."""

import hashlib

import numpy as np
import pytest
import scipy.sparse as sp

import falcata as flc


def _bin_md5(dataset: flc.Dataset, path) -> str:
    dataset.save_binary(str(path))
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _model_md5(dataset: flc.Dataset, seed: int = 7) -> str:
    params = {
        "device_type": "cpu",
        "objective": "regression",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "verbose": -1,
        "deterministic": True,
        "num_threads": 2,
        "seed": seed,
    }
    bst = flc.train(params, dataset, num_boost_round=6)
    return hashlib.md5(bst.model_to_string().encode("utf-8")).hexdigest()


def _make_tricky_matrix(nrow: int = 1200, ncol: int = 24, dtype=np.float32, seed: int = 123):
    rng = np.random.default_rng(seed)
    X = np.zeros((nrow, ncol), dtype=dtype)
    # Col 0: completely empty (all zeros)
    # Col 1: dense-ish so zero is NOT the most frequent bin (triggers zero-push path)
    mask1 = rng.random(nrow) < 0.85
    X[mask1, 1] = rng.normal(5.0, 1.0, size=mask1.sum()).astype(dtype)
    # Col 2: categorical with NaNs
    mask2 = rng.random(nrow) < 0.6
    X[mask2, 2] = rng.integers(0, 6, size=mask2.sum()).astype(dtype)
    X[::29, 2] = np.nan
    # Cols 3..12: mutually exclusive sparse columns (EFB bundling)
    for r in range(nrow):
        if r % 2 == 0 and r % 19 != 0:
            X[r, 3 + (r % 10)] = dtype(1.0 + (r % 4))
    # Remaining cols: sparse numeric with NaNs
    for c in range(13, ncol):
        m = rng.random(nrow) < 0.12
        X[m, c] = rng.normal(0.0, 2.0, size=m.sum()).astype(dtype)
        X[rng.random(nrow) < 0.02, c] = np.nan
    # Empty rows (every 19th row)
    X[::19, :] = 0
    y = rng.normal(0.0, 1.0, size=nrow).astype(np.float32)
    return X, y


def _to_sparse_with_explicit_zeros(X: np.ndarray, fmt, indptr_dtype):
    mat = fmt(X)
    mat.sort_indices()
    # Explicitly retain stored zero entries (scipy sparse addition drops them)
    # so zero-filtering parity reaches the C API directly.
    indptr = list(mat.indptr.astype(np.int64))
    indices = list(mat.indices.astype(np.int32))
    data = list(mat.data)
    if fmt is sp.csr_matrix:
        # Insert explicit 0.0 into a couple of rows that do not already store col 0.
        new_indptr = [0]
        new_indices = []
        new_data = []
        for r in range(X.shape[0]):
            s, e = indptr[r], indptr[r + 1]
            if r in (0, 5, 19, 100):
                new_indices.append(0)
                new_data.append(X.dtype.type(0.0))
            new_indices.extend(indices[s:e])
            new_data.extend(data[s:e])
            new_indptr.append(len(new_indices))
        out = sp.csr_matrix(
            (
                np.asarray(new_data, dtype=X.dtype),
                np.asarray(new_indices, dtype=np.int32),
                np.asarray(new_indptr, dtype=indptr_dtype),
            ),
            shape=X.shape,
        )
    else:
        # Insert explicit 0.0 into col 0 (which is empty in _make_tricky_matrix) at sorted rows.
        new_indptr = [0]
        new_indices = []
        new_data = []
        for c in range(X.shape[1]):
            s, e = indptr[c], indptr[c + 1]
            if c == 0:
                for r in (0, 5, 19, 100):
                    new_indices.append(r)
                    new_data.append(X.dtype.type(0.0))
            new_indices.extend(indices[s:e])
            new_data.extend(data[s:e])
            new_indptr.append(len(new_indices))
        out = sp.csc_matrix(
            (
                np.asarray(new_data, dtype=X.dtype),
                np.asarray(new_indices, dtype=np.int32),
                np.asarray(new_indptr, dtype=indptr_dtype),
            ),
            shape=X.shape,
        )
    out.has_sorted_indices = True
    out.has_canonical_format = True
    assert (out.data == 0.0).sum() >= 4
    return out


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("indptr_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("zero_as_missing", [False, True])
@pytest.mark.parametrize("enable_bundle", [True, False])
def test_csr_csc_bit_identical_bin_and_model(tmp_path, dtype, indptr_dtype, zero_as_missing, enable_bundle):
    X, y = _make_tricky_matrix(nrow=1200, ncol=24, dtype=dtype, seed=42)
    X_val, y_val = _make_tricky_matrix(nrow=300, ncol=24, dtype=dtype, seed=99)

    csr = _to_sparse_with_explicit_zeros(X, sp.csr_matrix, indptr_dtype)
    csc = _to_sparse_with_explicit_zeros(X, sp.csc_matrix, indptr_dtype)
    csr_val = _to_sparse_with_explicit_zeros(X_val, sp.csr_matrix, indptr_dtype)
    csc_val = _to_sparse_with_explicit_zeros(X_val, sp.csc_matrix, indptr_dtype)

    base_params = {
        "device_type": "cpu",
        "verbose": -1,
        "max_bin": 63,
        "min_data_in_bin": 1,
        "bin_construct_sample_cnt": 600,
        "zero_as_missing": zero_as_missing,
        "enable_bundle": enable_bundle,
    }
    p1 = {**base_params, "num_threads": 1}
    p4 = {**base_params, "num_threads": 4}

    ds_csr_t1 = flc.Dataset(csr, label=y, params=p1, categorical_feature=[2]).construct()
    ds_csr_t4 = flc.Dataset(csr, label=y, params=p4, categorical_feature=[2]).construct()
    ds_csc_t1 = flc.Dataset(csc, label=y, params=p1, categorical_feature=[2]).construct()
    ds_csc_t4 = flc.Dataset(csc, label=y, params=p4, categorical_feature=[2]).construct()

    md5_csr_t1 = _bin_md5(ds_csr_t1, tmp_path / "csr_t1.bin")
    md5_csr_t4 = _bin_md5(ds_csr_t4, tmp_path / "csr_t4.bin")
    md5_csc_t1 = _bin_md5(ds_csc_t1, tmp_path / "csc_t1.bin")
    md5_csc_t4 = _bin_md5(ds_csc_t4, tmp_path / "csc_t4.bin")

    assert md5_csr_t1 == md5_csr_t4
    assert md5_csr_t1 == md5_csc_t1
    assert md5_csr_t1 == md5_csc_t4

    model_csr_t1 = _model_md5(ds_csr_t1)
    assert model_csr_t1 == _model_md5(ds_csr_t4)
    assert model_csr_t1 == _model_md5(ds_csc_t4)

    # Reference validation dataset parity (CSR vs CSC, 1 vs 4 threads)
    val_csr_t1 = flc.Dataset(csr_val, label=y_val, reference=ds_csr_t1, params=p1).construct()
    val_csr_t4 = flc.Dataset(csr_val, label=y_val, reference=ds_csr_t4, params=p4).construct()
    val_csc_t4 = flc.Dataset(csc_val, label=y_val, reference=ds_csc_t4, params=p4).construct()

    md5_val_csr_t1 = _bin_md5(val_csr_t1, tmp_path / "val_csr_t1.bin")
    assert md5_val_csr_t1 == _bin_md5(val_csr_t4, tmp_path / "val_csr_t4.bin")
    assert md5_val_csr_t1 == _bin_md5(val_csc_t4, tmp_path / "val_csc_t4.bin")


@pytest.mark.parametrize("two_round", [False, True])
@pytest.mark.parametrize("header", [False, True])
def test_csv_text_construct_bit_identical(tmp_path, two_round, header):
    rng = np.random.default_rng(77)
    nrow, ncol = 1200, 12
    csv_path = tmp_path / f"data_h{int(header)}_tr{int(two_round)}.csv"
    with open(csv_path, "w") as f:
        if header:
            f.write(",".join(["label"] + [f"f{c}" for c in range(ncol)]) + "\n")
        for r in range(nrow):
            y = float(rng.normal())
            vals = [f"{y:.6f}"]
            for c in range(ncol):
                if c == 0:
                    # Dense-ish -> triggers zero-push path
                    v = 0.0 if (r % 6 == 0) else float(1 + (r % 5))
                    vals.append(f"{v:.4f}")
                elif c == 1:
                    # Categorical with missing values
                    vals.append("nan" if (r % 13 == 0) else str(r % 6))
                else:
                    if rng.random() < 0.2:
                        vals.append("nan" if rng.random() < 0.1 else f"{rng.normal():.5f}")
                    else:
                        vals.append("0")
            f.write(",".join(vals) + "\n")

    common = {
        "device_type": "cpu",
        "verbose": -1,
        "header": header,
        "two_round": two_round,
        "bin_construct_sample_cnt": 600,
        "max_bin": 63,
        "min_data_in_bin": 1,
    }
    ds1 = flc.Dataset(str(csv_path), params={**common, "num_threads": 1}, categorical_feature=[1]).construct()
    ds4 = flc.Dataset(str(csv_path), params={**common, "num_threads": 4}, categorical_feature=[1]).construct()

    assert _bin_md5(ds1, tmp_path / "csv1.bin") == _bin_md5(ds4, tmp_path / "csv4.bin")
    assert _model_md5(ds1) == _model_md5(ds4)


@pytest.mark.parametrize("two_round", [False, True])
def test_libsvm_text_construct_bit_identical(tmp_path, two_round):
    rng = np.random.default_rng(88)
    nrow, ncol = 1200, 16
    svm_path = tmp_path / f"data_tr{int(two_round)}.libsvm"
    with open(svm_path, "w") as f:
        for r in range(nrow):
            y = float(rng.normal())
            parts = [f"{y:.6f}"]
            if r % 6 != 0:
                parts.append(f"0:{1 + (r % 5)}")
            if r % 11 == 0:
                parts.append("1:nan")
            elif r % 3 != 0:
                parts.append(f"1:{r % 5}")
            for c in range(2, ncol):
                if rng.random() < 0.15:
                    parts.append(f"{c}:{rng.normal():.5f}")
            f.write(" ".join(parts) + "\n")

    common = {
        "device_type": "cpu",
        "verbose": -1,
        "two_round": two_round,
        "bin_construct_sample_cnt": 600,
        "max_bin": 63,
        "min_data_in_bin": 1,
    }
    ds1 = flc.Dataset(str(svm_path), params={**common, "num_threads": 1}, categorical_feature=[1]).construct()
    ds4 = flc.Dataset(str(svm_path), params={**common, "num_threads": 4}, categorical_feature=[1]).construct()

    assert _bin_md5(ds1, tmp_path / "svm1.bin") == _bin_md5(ds4, tmp_path / "svm4.bin")
    assert _model_md5(ds1) == _model_md5(ds4)
