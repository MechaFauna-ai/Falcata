# coding: utf-8
"""Bit-exactness and route-gate tests for fused 1-warp-per-feature Fix+Subtract and FixOnly kernels."""

import os
import re
import subprocess
import sys

import numpy as np
import pytest

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)

BASE = {
    "objective": "regression",
    "device_type": "cuda",
    "use_quantized_grad": True,
    "min_data_in_leaf": 20,
    "learning_rate": 0.1,
    "max_bin": 255,
    "verbosity": -1,
    "seed": 42,
}


def _make_data(rows, cols, with_nans=False, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((rows, cols)).astype(np.float32)
    # Zero-heavy subset so features require most-frequent-bin fix (mfb != 0) alongside mfb == 0 features.
    half = cols // 2
    X[:, :half] *= rng.random((rows, half)) < 0.6
    if with_nans:
        # With max_bin=255 and NaNs present, continuous columns produce 256 bins (span == 256).
        mask = rng.random((rows, cols)) < 0.02
        X[mask] = np.nan
    y = np.nan_to_num(X[:, :8]) @ rng.standard_normal(8) + rng.standard_normal(rows)
    return X, y.astype(np.float32)


def _train_model_str(X, y, params, rounds=4):
    p = {**BASE, **params}
    ds = flc.Dataset(X, label=y, params=p, free_raw_data=False)
    model = flc.train(p, ds, num_boost_round=rounds).model_to_string()
    return re.sub(r"^\[cuda_plan: .*\]$", "", model, flags=re.MULTILINE)


def _diag_probe(kind):
    if kind == "wide_live_and_batched":
        # >= 256 features exercises warp kernels on all CUDA architectures (sm_75 and sm_80+).
        X, y = _make_data(24_001, cols=260, with_nans=True, seed=101)
        params = {
            "quant_mode": "fixedpoint",
            "num_grad_quant_bins": 16,
            "max_depth": 8,
            "num_leaves": 255,
            "cuda_plan": "auto,device_tree_live_grid:4",
        }
        on = _train_model_str(X, y, params, rounds=3)
        off = _train_model_str(
            X,
            y,
            {**params, "cuda_plan": "auto,device_tree_live_grid:4,fix_subtract_masked:off,final_level_sub_in_find:off"},
            rounds=3,
        )
        assert on == off
    elif kind == "narrow_gated_off":
        # < 64 features must stay on the masked/batched path on all CUDA architectures.
        X, y = _make_data(12_001, cols=28, with_nans=False, seed=102)
        params = {
            "quant_mode": "stochastic",
            "max_depth": 6,
            "num_leaves": 63,
            "cuda_plan": "auto",
        }
        _train_model_str(X, y, params, rounds=2)
    else:
        raise ValueError(f"unknown probe kind: {kind}")


def _run_diag_probe(kind):
    env = dict(os.environ, FALCATA_DEBUG="diag")
    cmd = [
        sys.executable,
        "-c",
        "import runpy, sys; runpy.run_path(sys.argv[1])['_diag_probe'](sys.argv[2])",
        __file__,
        kind,
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"probe {kind} failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    return res.stdout + "\n" + res.stderr


@_REQUIRES_CUDA
@pytest.mark.parametrize("quant_mode", ["stochastic", "fixedpoint"])
@pytest.mark.parametrize(
    ("rows", "cols", "with_nans", "extra"),
    [
        pytest.param(16_001, 64, True, {"max_depth": 6, "num_leaves": 63}, id="nf64-span256"),
        pytest.param(
            40_001,
            260,
            True,
            {"max_depth": 8, "num_leaves": 255, "num_grad_quant_bins": 64},
            id="nf260-32to16-span256",
        ),
        pytest.param(
            20_001,
            260,
            True,
            {"max_depth": 7, "num_leaves": 127, "feature_fraction": 0.5},
            id="nf260-feature-fraction",
        ),
        pytest.param(
            20_001,
            260,
            False,
            {"max_depth": 6, "num_leaves": 63, "plan_prefix": "device_tree:off,device_levels:off,"},
            id="nf260-classic-batched",
        ),
    ],
)
def test_warp_fix_subtract_bit_identical_cuda(rows, cols, with_nans, extra, quant_mode):
    extra = dict(extra)
    plan_prefix = extra.pop("plan_prefix", "")
    X, y = _make_data(rows, cols, with_nans=with_nans, seed=7)
    base_cfg = {"quant_mode": quant_mode, **extra}
    on = _train_model_str(X, y, {**base_cfg, "cuda_plan": f"auto,{plan_prefix}fix_subtract_masked:on"})
    off = _train_model_str(
        X,
        y,
        {**base_cfg, "cuda_plan": f"auto,{plan_prefix}fix_subtract_masked:off,final_level_sub_in_find:off"},
    )
    assert on == off


@_REQUIRES_CUDA
def test_warp_fix_subtract_diag_routes_cuda():
    diag_wide = _run_diag_probe("wide_live_and_batched")
    assert re.search(r"device_tree_live_grid:.*fix_subtract=warp-batched", diag_wide), diag_wide
    assert re.search(r"device_tree_live_grid:.*fix_subtract=warp-live", diag_wide), diag_wide
    assert re.search(r"final_level_sub_in_find: pairs=64 fix=warp-live", diag_wide), diag_wide

    diag_narrow = _run_diag_probe("narrow_gated_off")
    assert re.search(r"device_tree_live_grid:.*fix_subtract=batched-masked", diag_narrow), diag_narrow
    assert re.search(r"final_level_sub_in_find: pairs=16 fix=batched", diag_narrow), diag_narrow
