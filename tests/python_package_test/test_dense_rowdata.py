# coding: utf-8
"""dense_rowdata trains sparse-ish CUDA data on the dense row-wise bin without regressing accuracy or determinism.

cuda_plan key dense_rowdata: a dataset whose features have an average sparse_rate (share of rows in each feature's
most frequent bin) of at least 0.25 gets the sparse row-wise bin on the host's heuristic, which forces a host
MultiValSparseBin build and slower sparse kernels on CUDA. With dense_rowdata enabled and the dense bin within a
quarter of the device's total memory:
- quantized training takes the dense bin at any average sparse_rate (byte-identical with dense_rowdata:off);
- non-quantized training takes the dense bin below 0.65 average sparse_rate (keeping CSR sparse at >= 0.65) and
  remains deterministic under nonquant_deterministic:on.
Also verifies that dense CUDA validation datasets created with reference=dtr keep dense bin storage for >=70%
(kSparseThreshold) sparse columns so GPU dense binning engages, while validation-specific gpu_construct:off and
CSR/CSC validation matrices do not force dense GPU construct or mutate a live booster's cuda_plan.
"""

import os
import re

import numpy as np
import pytest
from scipy import sparse as sp

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)

BASE = {
    "objective": "regression",
    "device_type": "cuda",
    "num_leaves": 63,
    "max_depth": 6,
    "min_data_in_leaf": 5,
    "learning_rate": 0.1,
    "max_bin": 255,
    "quant_mode": "stochastic",
    "verbosity": -1,
    "seed": 5,
}

# (rows, columns, share of columns that are sparse, zero share of those, NaN share of the rest, values per column or 0, params)
SHAPES = {
    "mild": (40_001, 30, 1.0, 0.3, 0.0, 0, {}),
    "sparse_continuous": (40_001, 60, 0.5, 0.9, 0.0, 0, {}),
    "very_sparse_wide": (20_001, 400, 1.0, 0.99, 0.0, 0, {"objective": "binary"}),
    "zeros_and_nans": (40_001, 40, 0.5, 0.8, 0.3, 0, {"feature_fraction": 0.5}),
    "four_bit": (40_001, 50, 0.6, 0.8, 0.0, 4, {"quant_mode": "fixedpoint"}),
    "few_values": (40_001, 60, 0.2, 0.6, 0.0, 4, {"num_leaves": 255, "max_depth": 8, "feature_fraction": 0.5}),
    "bagged_multiclass": (
        30_001,
        30,
        0.7,
        0.7,
        0.0,
        12,
        {"objective": "multiclass", "num_class": 3, "bagging_fraction": 0.7, "bagging_freq": 1},
    ),
}

# the non-quantized checks: the fp64 default, bagged, and feature-sampled
NONQUANT = ["sparse_continuous", "zeros_and_nans", "bagged_multiclass"]

_ROW_DATA_LINE = re.compile(r"CUDARowData: \d+-bit row data|CUDARowData: 4-bit packed row data")


def _data(rows, cols, sparse_cols, zero_frac, nan_frac, levels):
    rng = np.random.default_rng(23)
    X = (
        rng.integers(0, levels, size=(rows, cols)).astype(np.float32)
        if levels
        else rng.standard_normal((rows, cols)).astype(np.float32)
    )
    n_sparse = int(round(sparse_cols * cols))
    X[:, :n_sparse][rng.random((rows, n_sparse)) < zero_frac] = 0.0
    if nan_frac:
        X[:, n_sparse:][rng.random((rows, cols - n_sparse)) < nan_frac] = np.nan
    z = np.nan_to_num(X[:, 0]) + 0.5 * np.nan_to_num(X[:, -1]) + 0.3 * rng.standard_normal(rows)
    return X, z


def _train(X, z, params, plan, rounds=6):
    p = dict(params)
    if plan:
        p["cuda_plan"] = plan
    y = z
    if p["objective"] == "binary":
        y = (z > np.median(z)).astype(np.float32)
    elif p["objective"] == "multiclass":
        y = np.digitize(z, np.quantile(z, [1 / 3, 2 / 3])).astype(np.float32)
    ds = flc.Dataset(X, label=y, params=p)
    model = flc.train(p, ds, num_boost_round=rounds).model_to_string()
    return re.sub(r"^\[cuda_plan: .*\]$", "", model, flags=re.M)


def _dense_row_data(capfd, X, z, params, plan):
    """whether training put dense row data on the device (CUDARowData reports only the dense layout)"""
    capfd.readouterr()
    _train(X, z, {**params, "verbosity": 1}, plan, rounds=1)
    out = capfd.readouterr()
    return bool(_ROW_DATA_LINE.search(out.out + out.err))


@_REQUIRES_CUDA
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_dense_rowdata_bit_identical(shape):
    rows, cols, sparse_cols, zero_frac, nan_frac, levels, extra = SHAPES[shape]
    X, z = _data(rows, cols, sparse_cols, zero_frac, nan_frac, levels)
    params = {**BASE, **extra}
    assert _train(X, z, params, "") == _train(X, z, params, "dense_rowdata:off")


@_REQUIRES_CUDA
def test_dense_rowdata_engagement_by_sparsity(capfd):
    # Moderate sparse_rate (~0.45): both quantized and non-quantized engage dense rowdata when enabled.
    rows, cols, sparse_cols, zero_frac, nan_frac, levels, extra = SHAPES["sparse_continuous"]
    X, z = _data(rows, cols, sparse_cols, zero_frac, nan_frac, levels)
    params = {**BASE, **extra}
    assert _dense_row_data(capfd, X, z, params, "")
    assert not _dense_row_data(capfd, X, z, params, "dense_rowdata:off")
    assert _dense_row_data(capfd, X, z, {**params, "quant_mode": "none"}, "")
    assert not _dense_row_data(capfd, X, z, {**params, "quant_mode": "none"}, "dense_rowdata:off")

    # Boundary around 0.65 average sparse_rate (most-frequent-bin share):
    # Use exact binary-representable fractions (41/64 = 0.640625 < 0.65 -> dense; 42/64 = 0.65625 >= 0.65 -> sparse)
    # so float32 sparse_rate accumulation has zero rounding ambiguity regardless of column count.
    n_bnd, m_bnd = 8192, 8
    rng_bnd = np.random.default_rng(1042)
    base_bnd = rng_bnd.standard_normal((n_bnd, m_bnd)).astype(np.float32)
    base_bnd[base_bnd == 0.0] = 1.0
    X_below = base_bnd.copy()
    X_below[: (n_bnd * 41) // 64, :] = 0.0  # exact 0.640625 sparse_rate
    z_below = X_below[:, 0] + 0.5 * X_below[:, 1]
    assert _dense_row_data(capfd, X_below, z_below, {**BASE, "quant_mode": "none"}, "")

    X_above = base_bnd.copy()
    X_above[: (n_bnd * 42) // 64, :] = 0.0  # exact 0.65625 sparse_rate -> sparse (>= 0.65)
    z_above = X_above[:, 0] + 0.5 * X_above[:, 1]
    assert not _dense_row_data(capfd, X_above, z_above, {**BASE, "quant_mode": "none"}, "")
    assert _dense_row_data(capfd, X_above, z_above, BASE, "")

    # High sparse_rate (~0.99): quantized stays dense, while non-quantized keeps sparse CSR rowdata.
    v_rows, v_cols, v_sc, v_zf, v_nf, v_lv, v_extra = SHAPES["very_sparse_wide"]
    Xv, zv = _data(v_rows, v_cols, v_sc, v_zf, v_nf, v_lv)
    v_params = {**BASE, **v_extra}
    assert _dense_row_data(capfd, Xv, zv, v_params, "")
    assert not _dense_row_data(capfd, Xv, zv, {**v_params, "quant_mode": "none"}, "")


@_REQUIRES_CUDA
def test_cuda_valid_dataset_uses_dense_gpu_construct_and_csr_csc_parity(capfd):
    """Dense CUDA validation datasets built with reference=dtr keep dense bins for >=70% (kSparseThreshold)
    sparse columns so GPU dense binning engages; validation-specific gpu_construct:off on the same reference
    disables it without clobbering the process-global plan; CSR/CSC validation datasets keep sparse bins and
    match dense validation RMSE."""
    rows, cols, sparse_cols, zero_frac, nan_frac, levels, _ = SHAPES["sparse_continuous"]
    X, y = _data(rows, cols, sparse_cols, zero_frac, nan_frac, levels)
    X_tr, y_tr = X[:30_000], y[:30_000].astype(np.float32)
    X_va, y_va = X[30_000:], y[30_000:].astype(np.float32)

    capfd.readouterr()
    ds_p = {"device_type": "cuda", "max_bin": 63, "verbosity": 2}
    dtr = flc.Dataset(X_tr, label=y_tr, params=ds_p).construct()
    dva = flc.Dataset(X_va, label=y_va, reference=dtr, params=ds_p).construct()
    out = capfd.readouterr()
    log = out.out + out.err
    assert "ineligible (sparse bin storage)" not in log
    assert f"binned {len(X_va)} x {cols} dense matrix on device" in log

    # Same reference, but validation explicitly disables gpu_construct: must skip GPU dense binning
    # and restore the process-global plan so a subsequent dense validation still uses GPU binning.
    capfd.readouterr()
    ds_p_val_off = {"device_type": "cuda", "max_bin": 63, "cuda_plan": "auto,gpu_construct:off", "verbosity": 2}
    dva_host = flc.Dataset(X_va, label=y_va, reference=dtr, params=ds_p_val_off).construct()
    out_off = capfd.readouterr()
    assert f"binned {len(X_va)} x {cols} dense matrix on device" not in (out_off.out + out_off.err)

    capfd.readouterr()
    dva_after = flc.Dataset(X_va, label=y_va, reference=dtr, params=ds_p).construct()
    out_after = capfd.readouterr()
    assert f"binned {len(X_va)} x {cols} dense matrix on device" in (out_after.out + out_after.err)

    # CSR/CSC validation datasets against the same reference preserve sparse bin storage (no forced dense blowup).
    dva_csr = flc.Dataset(sp.csr_matrix(X_va), label=y_va, reference=dtr, params=ds_p).construct()
    dva_csc = flc.Dataset(sp.csc_matrix(X_va), label=y_va, reference=dtr, params=ds_p).construct()

    tr_p = {
        "device_type": "cuda",
        "objective": "regression",
        "metric": "rmse",
        "quant_mode": "none",
        "num_leaves": 31,
        "max_depth": 5,
        "max_bin": 63,
        "learning_rate": 0.1,
        "cuda_plan": "auto,nonquant_deterministic:on",
        "seed": 11,
        "verbosity": 2,
    }
    res_all = {}
    flc.train(
        tr_p,
        dtr,
        num_boost_round=6,
        valid_sets=[dva, dva_after, dva_host, dva_csr, dva_csc],
        valid_names=["gpu_dense", "gpu_dense_after", "host_dense", "csr", "csc"],
        callbacks=[flc.record_evaluation(res_all)],
    )
    for name in ("gpu_dense_after", "host_dense", "csr", "csc"):
        np.testing.assert_allclose(res_all["gpu_dense"]["rmse"], res_all[name]["rmse"], rtol=1e-6, atol=1e-6)

    # Independently verify that both CSR and CSC validation datasets kept sparse bin storage (not forced dense).
    sparse_re = re.compile(r"CUDAColumnData: ([1-9]\d*) of \d+ columns are sparse-encoded")
    for sparse_mat in (sp.csr_matrix(X_va), sp.csc_matrix(X_va)):
        dva_sp = flc.Dataset(sparse_mat, label=y_va, reference=dtr, params=ds_p).construct()
        capfd.readouterr()
        flc.train(tr_p, dtr, num_boost_round=1, valid_sets=[dva_sp])
        sp_log = capfd.readouterr()
        assert sparse_re.search(sp_log.out + sp_log.err)


@_REQUIRES_CUDA
def test_nonquant_dense_rowdata_oblivious_parity():
    """Oblivious non-quantized training on moderately sparse data matches dense_rowdata:off."""
    rows, cols, sparse_cols, zero_frac, nan_frac, levels, _ = SHAPES["sparse_continuous"]
    X, y = _data(rows, cols, sparse_cols, zero_frac, nan_frac, levels)
    params = {
        **BASE,
        "quant_mode": "none",
        "tree_growth": "oblivious",
        "max_depth": 5,
        "num_leaves": 32,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.5,
    }
    ds = flc.Dataset(X, label=y.astype(np.float32), params=params)
    bst_on = flc.train({**params, "cuda_plan": "auto,dense_rowdata:on"}, ds, num_boost_round=8)
    bst_off = flc.train({**params, "cuda_plan": "auto,dense_rowdata:off"}, ds, num_boost_round=8)
    assert "[tree_growth: oblivious]" in bst_on.model_to_string()
    assert "[tree_growth: oblivious]" in bst_off.model_to_string()
    np.testing.assert_allclose(bst_on.predict(X[:2000]), bst_off.predict(X[:2000]), rtol=1e-4, atol=1e-4)


@_REQUIRES_CUDA
@pytest.mark.parametrize("shape", NONQUANT)
def test_dense_rowdata_nonquantized_deterministic_and_parity(shape):
    rows, cols, sparse_cols, zero_frac, nan_frac, levels, extra = SHAPES[shape]
    X, z = _data(rows, cols, sparse_cols, zero_frac, nan_frac, levels)
    params = {**BASE, **extra, "quant_mode": "none"}
    det = "auto,nonquant_deterministic:on"
    det_off = det + ",dense_rowdata:off"
    # Both dense and sparse layouts must be bit-identical run-to-run under nonquant_deterministic:on.
    dense_first = _train(X, z, params, det)
    assert dense_first == _train(X, z, params, det)
    sparse_first = _train(X, z, params, det_off)
    assert sparse_first == _train(X, z, params, det_off)
    # Predictions across layouts must agree closely.
    y = z
    if params["objective"] == "binary":
        y = (z > np.median(z)).astype(np.float32)
    elif params["objective"] == "multiclass":
        y = np.digitize(z, np.quantile(z, [1 / 3, 2 / 3])).astype(np.float32)
    ds = flc.Dataset(X, label=y, params=params)
    b_on = flc.train({**params, "cuda_plan": det}, ds, num_boost_round=6)
    b_off = flc.train({**params, "cuda_plan": det_off}, ds, num_boost_round=6)
    np.testing.assert_allclose(b_on.predict(X[:1000]), b_off.predict(X[:1000]), rtol=1e-4, atol=1e-4)


@_REQUIRES_CUDA
def test_dense_rowdata_multi_gpu_decided_once(capfd):
    """num_gpu > 1: NCCLGBDT decides the size rule ONCE for all ranks (the largest rank's rows against the smallest total
    memory over the ranks' devices) and hands it to every rank's Dataset (Dataset::SetDenseRowDataFits), so the ranks
    lay out the same row-wise bin and all-reduce histograms of one shape. On a one-GPU box the topology clamps num_gpu
    to one rank, which still trains through the per-rank Dataset (CopySubrowToDevice) and the decision. Skipped where
    the NCCL library is not loadable (it is dlopen'ed: put libnccl.so.2 on LD_LIBRARY_PATH to run it)."""
    rows, cols, sparse_cols, zero_frac, nan_frac, levels, extra = SHAPES["sparse_continuous"]
    X, z = _data(rows, cols, sparse_cols, zero_frac, nan_frac, levels)
    params = {**BASE, **extra, "num_gpu": 2, "verbosity": 2}
    capfd.readouterr()
    _train(X, z, params, "", rounds=2)
    out = capfd.readouterr()
    log = out.out + out.err
    if "needs the NCCL library" in log:
        pytest.skip("NCCL library not loadable")
    # one decision for the whole training
    decisions = re.findall(
        r"dense_rowdata \(multi-GPU\): (\d+) rows per rank, smallest device (\d+) bytes: "
        r"dense row-wise bin (fits|does not fit)",
        log,
    )
    assert len(decisions) == 1
    assert decisions[0][2] == "fits"
    n_ranks = re.search(r"Using GPU devices (\d+(?:,\d+)*)", log).group(1).count(",") + 1
    # the rows are split over the ranks that train, not over the node's devices: rank 0's share is ceil(rows / ranks)
    assert int(decisions[0][0]) == -(-rows // n_ranks)
    # every rank lays out its rows; with one rank the parent's single-GPU learner reports too
    assert len(_ROW_DATA_LINE.findall(log)) == max(n_ranks, 2)
