# coding: utf-8
"""CUDA training must train the same model with the default plan, device_tree:off and device_levels:off.

The default plan runs the complete device tree (cuda_plan key device_tree) where its depth bound holds (positive
max_depth and 2^max_depth <= num_leaves + 1, any depth) and leaves every other shape to the device_levels prefix and
the host flow; device_tree:off restores the prefix flow, device_levels:off the host flow. The sweep covers eligible shapes
(a full and a one-short leaf budget, regression, binary and multiclass, bagging, feature_fraction, missing values) and
shapes outside the bound, whose models must not change either.
"""

import hashlib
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


def _model_md5(params, X, y, rounds):
    booster = flc.train(params, flc.Dataset(X, label=y, params=params), num_boost_round=rounds)
    lines = [line for line in booster.model_to_string().splitlines() if "cuda_plan" not in line]
    return hashlib.md5("\n".join(lines).encode()).hexdigest()


def _data(objective, rows=6000, cols=12, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((rows, cols)).astype(np.float32)
    X[rng.random(X.shape) < 0.05] = np.nan
    z = np.nan_to_num(X[:, 0]) + 0.5 * np.nan_to_num(X[:, 1]) * np.nan_to_num(X[:, 2]) + 0.3 * rng.normal(size=rows)
    if objective == "multiclass":
        return X, np.digitize(z, [-1.0, 0.0, 1.0]).astype(np.float32)
    if objective == "binary":
        return X, (z > 0).astype(np.float32)
    return X, z.astype(np.float32)


@_REQUIRES_CUDA
@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize(
    ("leaves", "depth", "extra"),
    [
        (64, 6, {}),  # eligible: 2^6 <= 64
        (63, 6, {"bagging_fraction": 0.6, "bagging_freq": 1}),  # eligible: 2^6 <= 63 + 1
        (31, 5, {"feature_fraction": 0.5}),  # eligible, feature-sampled
        (8191, 13, {"min_data_in_leaf": 1}),  # eligible past depth 12: levels wider than the shared select
        (40, 6, {}),  # outside the bound (a binding leaf budget): selective growth on the host
        (31, -1, {}),  # unlimited depth: the host flow
    ],
)
def test_device_tree_default_same_model_cuda(objective, leaves, depth, extra):
    X, y = _data(objective)
    params = {
        "device_type": "cuda",
        "objective": objective,
        "num_leaves": leaves,
        "max_depth": depth,
        "min_data_in_leaf": 5,
        "use_quantized_grad": True,
        "quant_mode": "stochastic",
        "verbose": -1,
        "seed": 3,
        **extra,
    }
    if objective == "multiclass":
        params["num_class"] = 4
    host = _model_md5({**params, "cuda_plan": "auto,device_levels:off"}, X, y, 12)
    assert _model_md5({**params, "cuda_plan": "auto,device_tree:off"}, X, y, 12) == host
    assert _model_md5({**params, "cuda_plan": "auto"}, X, y, 12) == host


_ENGAGE = (
    "import sys, numpy as np, falcata as flc\n"
    "rng = np.random.default_rng(1)\n"
    "X = rng.standard_normal((20000, 10)).astype(np.float32)\n"
    "y = (X[:, 0] + X[:, 1] > 0).astype(np.float32)\n"
    "p = {'device_type': 'cuda', 'objective': 'binary', 'verbose': -1, 'quant_mode': 'stochastic',\n"
    "     'use_quantized_grad': True, 'cuda_plan': sys.argv[1],\n"
    "     'num_leaves': int(sys.argv[2]), 'max_depth': int(sys.argv[3])}\n"
    "flc.train(p, flc.Dataset(X, label=y, params=p), num_boost_round=3)\n"
)


def _diag(plan, leaves=64, depth=6):
    env = dict(os.environ, FALCATA_DEBUG="diag")
    args = [sys.executable, "-c", _ENGAGE, plan, str(leaves), str(depth)]
    return subprocess.run(args, env=env, capture_output=True, text=True, check=True).stderr


@_REQUIRES_CUDA
def test_device_tree_default_engages_cuda():
    # the default plan runs the whole depth-bounded tree on the device (diag names its 6 device-driven levels and one
    # complete tree per round); device_tree:off restores the prefix's 5 levels, device_levels:off the host flow
    on = _diag("auto")
    assert "device_levels: 6 device-driven levels per tree" in on
    assert on.count("device_tree: complete depth=6 ") == 3
    assert not re.search(r"device_tree: fallback \((?!plan_off\))", on)
    assert "host fallback" not in on
    prefix = _diag("auto,device_tree:off")
    assert "device_levels: 5 device-driven levels per tree" in prefix
    assert "device_tree: complete" not in prefix
    assert "device_tree: fallback (plan_off) route=prefix" in prefix
    host = _diag("auto,device_levels:off")
    assert "device-driven levels per tree" not in host
    assert "device_tree: complete" not in host
    assert "device_tree: fallback (plan_off) route=host_two_sync" in host


@_REQUIRES_CUDA
@pytest.mark.parametrize(("leaves", "depth"), [(8192, 13), (16384, 14)])
def test_device_tree_default_engages_past_depth_12_cuda(leaves, depth):
    # no depth bound: the final levels (4096 / 8192 splits) select over global scratch, every round a complete tree
    diag = _diag("auto", leaves, depth)
    assert diag.count(f"device_tree: complete depth={depth} ") == 3, diag[-3000:]
    assert not re.search(r"device_tree: fallback \((?!plan_off\))", diag)
    assert re.search(
        rf"device_tree: scratch estimate .* for max_depth {depth}, {1 << (depth - 2)} searched pairs, 1 "
        rf"chunks of {1 << (depth - 2)} pairs",
        diag,
    ), diag[-3000:]


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    ("leaves", "depth"),
    [
        # a binding leaf budget: selective growth, its levels on the device up to the first binding level
        (40, 6),
        # one leaf short of depth 13's bound (2^13 > 8190 + 1): just outside the complete tree
        (8190, 13),
        (255, -1),
    ],
)
def test_device_tree_default_reports_fallback_cuda(leaves, depth):
    # outside the depth bound the default runs the selective device levels and reports, under diag, the level each
    # tree handed over at (dynamic R1), not a fallback line; from 16 leaves (cuda_plan key selective_r3_device) the
    # device's own selective loop takes the tree at that level instead and reports `selective_r3_device: complete`,
    # while a tree the levels finish keeps its hand-off line. One of the two lines per tree
    hand_off = r"device_tree: selective hand-off at level \d+ \((binding|complete)\)"
    diag = _diag("auto", leaves, depth)
    assert "device_tree: complete" not in diag
    assert "device_tree: fallback (" not in diag, diag[-3000:]
    assert len(re.findall(hand_off, diag)) + diag.count("selective_r3_device: complete") == 3, diag[-3000:]
    # every case has 16 leaves or more, so a tree that reaches a binding level is never the host's
    assert "(binding)" not in diag, diag[-3000:]
    # selective_r3_device:off: the host's selective loop takes every tree from its hand-off level
    # (8190 leaves at depth 13: the trees reach the depth limit on the device, no valid leaf left: complete)
    r3_off = _diag("auto,selective_r3_device:off", leaves, depth)
    assert not re.search(r"device_tree: fallback \((?!plan_off\))", r3_off), r3_off[-3000:]
    assert len(re.findall(hand_off, r3_off)) == 3, r3_off[-3000:]
    assert "selective_r3_device: complete" not in r3_off
    # device_tree:off: the host's selective loop runs every level
    off = _diag("auto,device_tree:off", leaves, depth)
    assert "device_levels: host fallback (plan_off)" in off
    assert "device_tree: fallback (plan_off) route=selective_two_sync" in off
    assert "selective hand-off" not in off
