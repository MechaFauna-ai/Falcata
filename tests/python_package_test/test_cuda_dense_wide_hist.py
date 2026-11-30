# coding: utf-8
"""CUDA training must train the same model with or without cuda_plan key dense_wide_hist.

The key divides the feature partitions of quantized dense 8/16-bit row data against a 2x shared histogram table
(12288 bins instead of 6144) when that gives fewer partitions, and instantiates the quantized dense construct kernels
with the 2x table. The histogram's global layout and its integer sums are the same, so the model is byte-identical
with the key off. The sweep covers shapes where the key engages (28 x 255 bins: one partition instead of two; 60 x
255: two instead of three; 100 x 63: one instead of two), shapes where the gate declines (20 x 255: one partition
already; 4-bit packable columns), feature sampling (the compact view derives its partitions from the source partitions), bagging (the same
kernels over the bag), the multiclass objective, deep trees and both quantized modes. (Quantized training on CUDA
rejects columns of more than 256 bins, so a large-bin partition never exists under the key's gate.)
"""

import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _model_md5(params, X, y, rounds):
    ds = flc.Dataset(X, label=y, params=params)
    booster = flc.train(params, ds, num_boost_round=rounds)
    lines = [line for line in booster.model_to_string().splitlines() if "cuda_plan" not in line]
    return hashlib.md5("\n".join(lines).encode()).hexdigest()


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    ("cols", "max_bin", "objective", "leaves", "depth", "feature_fraction", "bagging", "quant"),
    [
        (28, 255, "binary", 1023, 10, 1.0, 1.0, "stochastic"),
        (60, 255, "regression", 255, 8, 1.0, 1.0, "fixedpoint"),
        (100, 63, "regression", 127, 7, 1.0, 1.0, "stochastic"),
        (28, 255, "binary", 255, 8, 0.5, 0.7, "stochastic"),
        (40, 255, "multiclass", 63, 6, 1.0, 1.0, "fixedpoint"),
        (20, 255, "regression", 255, 8, 1.0, 1.0, "stochastic"),
        (300, 31, "regression", 255, 8, 1.0, 1.0, "stochastic"),
        (240, 31, "regression", 255, 8, 1.0, 1.0, "fixedpoint"),
        (150, 63, "regression", 255, 8, 1.0, 0.6, "stochastic"),
        (300, 15, "regression", 255, 8, 1.0, 0.6, "stochastic"),
    ],
)
def test_dense_wide_hist_is_bit_identical_cuda(
    cols, max_bin, objective, leaves, depth, feature_fraction, bagging, quant
):
    rows = 40009
    rng = np.random.default_rng(3)
    X = rng.standard_normal((rows, cols)).astype(np.float32)
    if max_bin <= 15:
        X = np.floor(X * 2.0).astype(np.float32)  # few distinct values: 4-bit packable columns
    X[rng.random(X.shape) < 0.02] = np.nan
    z = np.nan_to_num(X[:, 0]) + 0.5 * np.nan_to_num(X[:, 1]) * np.nan_to_num(X[:, 2]) + 0.3 * rng.normal(size=rows)
    if objective == "multiclass":
        y = np.digitize(z, [-1.0, 0.0, 1.0]).astype(np.float32)
    elif objective == "binary":
        y = (z > 0).astype(np.float32)
    else:
        y = z.astype(np.float32)
    params = {
        "device_type": "cuda",
        "objective": objective,
        "num_leaves": leaves,
        "max_depth": depth,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "max_bin": max_bin,
        "feature_fraction": feature_fraction,
        "quant_mode": quant,
        "verbose": -1,
        "seed": 5,
    }
    if objective == "multiclass":
        params["num_class"] = 4
    if bagging < 1.0:
        params["bagging_fraction"] = bagging
        params["bagging_freq"] = 1
    on = _model_md5({**params, "cuda_plan": "auto"}, X, y, 10)
    off = _model_md5({**params, "cuda_plan": "auto,dense_wide_hist:off"}, X, y, 10)
    assert on == off


def _probe_dense_wide_hist_96k_diag(plan):
    rows, cols = 40009, 420
    rng = np.random.default_rng(7)
    X = rng.standard_normal((rows, cols)).astype(np.float32)
    z = X[:, 0] + 0.5 * X[:, 1] * X[:, 2] + 0.3 * rng.normal(size=rows)
    y = (z > 0).astype(np.float32)
    params = {
        "device_type": "cuda",
        "objective": "binary",
        "num_leaves": 63,
        "max_depth": 6,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "max_bin": 255,
        "feature_fraction": 0.5,
        "quant_mode": "fixedpoint",
        "verbosity": 1,
        "seed": 11,
        "cuda_plan": plan,
    }
    ds = flc.Dataset(X, label=y, params=params)
    flc.train(params, ds, num_boost_round=3)


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    ("feature_fraction", "bagging"),
    [
        (1.0, 1.0),
        (0.5, 1.0),
        (0.5, 0.7),
    ],
)
def test_dense_wide_hist_96k_is_bit_identical_cuda(feature_fraction, bagging):
    """Wide 8-bit data (>= 4 partitions at 96 KB dynamic SMEM) must match 48 KB static bit-for-bit."""
    rows, cols = 40009, 420
    rng = np.random.default_rng(7)
    X = rng.standard_normal((rows, cols)).astype(np.float32)
    z = X[:, 0] + 0.5 * X[:, 1] * X[:, 2] + 0.3 * rng.normal(size=rows)
    y = (z > 0).astype(np.float32)
    params = {
        "device_type": "cuda",
        "objective": "binary",
        "num_leaves": 63,
        "max_depth": 6,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "max_bin": 255,
        "feature_fraction": feature_fraction,
        "quant_mode": "fixedpoint",
        "verbose": -1,
        "seed": 11,
    }
    if bagging < 1.0:
        params["bagging_fraction"] = bagging
        params["bagging_freq"] = 1
    on = _model_md5({**params, "cuda_plan": "auto,dense_wide_hist_96k:on"}, X, y, 8)
    off = _model_md5({**params, "cuda_plan": "auto,dense_wide_hist_96k:off"}, X, y, 8)
    assert on == off


@_REQUIRES_CUDA
def test_dense_wide_hist_96k_engages_diag_cuda():
    """FALCATA_DEBUG=diag must confirm dense_wide_hist_96k engages on wide 8-bit data when on and not when off."""
    child = "import runpy,sys; runpy.run_path(sys.argv[1])['_probe_dense_wide_hist_96k_diag'](sys.argv[2])"
    for plan, expected in [("auto,dense_wide_hist_96k:on", True), ("auto,dense_wide_hist_96k:off", False)]:
        res = subprocess.run(
            [sys.executable, "-c", child, __file__, plan],
            env=dict(os.environ, FALCATA_DEBUG="diag"),
            capture_output=True,
            text=True,
            check=False,
        )
        out = res.stdout + "\n" + res.stderr
        assert res.returncode == 0, out
        assert ("dense_wide_hist_96k" in out) is expected, out


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    ("cols", "n_vals", "max_bin", "extra_plan"),
    [
        (300, 14, 15, ""),  # PackNibble4 wide partition (> blockDim.x cols)
        (300, 5, 15, ",pack_radix5:on"),  # PackRadix32<5, 13>
        (300, 6, 15, ",pack_radix6:on"),  # PackRadix32<6, 12>
        (300, 7, 15, ",pack_radix7:on"),  # PackRadix32<7, 11>
        (300, 7, 15, ",pack_bit3:on"),  # PackBit3x32
        (300, 31, 31, ""),  # PackRaw8 wide partition
    ],
)
def test_wide_partition_row_batch_is_bit_identical_cuda(cols, n_vals, max_bin, extra_plan):
    """Wide-partition ConstructRowBatch2 must match row_batch:off bit-for-bit across all pack codecs."""
    rows = 30007
    rng = np.random.default_rng(19)
    X = rng.integers(0, n_vals, size=(rows, cols)).astype(np.float32)
    y = (X[:, 0] - 0.5 * X[:, 1] + 0.3 * rng.normal(size=rows)).astype(np.float32)
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "num_leaves": 63,
        "max_depth": 6,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "max_bin": max_bin,
        "quant_mode": "fixedpoint",
        "verbose": -1,
        "seed": 13,
    }
    on = _model_md5({**params, "cuda_plan": f"auto{extra_plan}"}, X, y, 8)
    off = _model_md5({**params, "cuda_plan": f"auto{extra_plan},row_batch:off"}, X, y, 8)
    assert on == off
