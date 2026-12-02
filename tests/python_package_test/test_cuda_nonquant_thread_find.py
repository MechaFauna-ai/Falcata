# coding: utf-8
"""Non-quantized FP64 1-thread-per-task split finder bit-identity and graph-reuse tests.

Verifies exact model MD5 parity between find_nonquant_thread:on (default),
find_nonquant_thread:off, and CPU across:
  - indirect device-tree graphs (feature_fraction < 1 with NaNs / mixed task counts)
  - mixed numerical + categorical datasets (1 and 20 categorical cols, with/without sampling)
  - lambda_l1, path_smooth, lambda_l1 + path_smooth (per-leaf thread kernel via smcount=1 and
    block-kernel SplitGainBoundsF32 pruning vs CPU), and max_delta_step (level and per-leaf)
  - NaNs / missing values / zero_as_missing, max_depth=6 and -1, num_leaves=63 and 255
"""

import hashlib
import json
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


def _model_md5(params, X, y, rounds, *, categorical_feature="auto"):
    ds = flc.Dataset(X, label=y, params=params, categorical_feature=categorical_feature)
    booster = flc.train(params, ds, num_boost_round=rounds)
    lines = [line for line in booster.model_to_string().splitlines() if "cuda_plan" not in line]
    return hashlib.md5("\n".join(lines).encode()).hexdigest()


def _base_params(**extra):
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "use_quantized_grad": False,
        "quant_mode": "none",
        "deterministic": True,
        "min_data_in_leaf": 20,
        "learning_rate": 0.1,
        "seed": 42,
        "verbose": -1,
    }
    params.update(extra)
    return params


def _assert_thread_parity(params, X, y, rounds=10, *, categorical_feature="auto"):
    on = _model_md5(
        {**params, "cuda_plan": "auto,nonquant_deterministic:on,find_nonquant_thread:on"},
        X,
        y,
        rounds,
        categorical_feature=categorical_feature,
    )
    off = _model_md5(
        {**params, "cuda_plan": "auto,nonquant_deterministic:on,find_nonquant_thread:off"},
        X,
        y,
        rounds,
        categorical_feature=categorical_feature,
    )
    assert on == off


@_REQUIRES_CUDA
@pytest.mark.parametrize(("max_depth", "num_leaves"), [(6, 63), (-1, 63), (-1, 255)])
def test_nonquant_thread_indirect_device_graph_bit_identical_cuda(max_depth, num_leaves):
    rng = np.random.default_rng(101)
    n, m = 8000, 400
    X = rng.standard_normal((n, m)).astype(np.float32)
    X[:, :240] = np.where(rng.random((n, 240)) < 0.06, np.nan, X[:, :240])
    y = (np.nan_to_num(X[:, :20]) @ rng.standard_normal(20) + rng.standard_normal(n)).astype(np.float32)
    params = _base_params(
        num_leaves=num_leaves,
        max_depth=max_depth,
        feature_fraction=0.2,
    )
    _assert_thread_parity(params, X, y, rounds=12)

    if max_depth == 6:
        # Also verify indirect on vs off match bit-for-bit with thread finder active.
        ind_on = _model_md5(
            {
                **params,
                "cuda_plan": "auto,nonquant_deterministic:on,find_nonquant_thread:on,device_graph_indirect:on",
            },
            X,
            y,
            rounds=12,
        )
        ind_off = _model_md5(
            {
                **params,
                "cuda_plan": "auto,nonquant_deterministic:on,find_nonquant_thread:on,device_graph_indirect:off",
            },
            X,
            y,
            rounds=12,
        )
        assert ind_on == ind_off


@_REQUIRES_CUDA
def test_nonquant_thread_indirect_graph_reuse_diag_cuda():
    code = (
        "import sys, json, numpy as np, falcata as flc\n"
        "rng = np.random.default_rng(107)\n"
        "n, m = 6000, 400\n"
        "X = rng.integers(0, 5, size=(n, m)).astype(np.float32)\n"
        "X[:, :240] = np.where(rng.random((n, 240)) < 0.06, np.nan, X[:, :240])\n"
        "y = (np.nan_to_num(X[:, :20]) @ rng.standard_normal(20) + rng.standard_normal(n)).astype(np.float32)\n"
        "p = dict(json.loads(sys.argv[1]), cuda_plan=sys.argv[2])\n"
        "flc.train(p, flc.Dataset(X, label=y, params=p), num_boost_round=25)\n"
    )
    params = _base_params(num_leaves=63, max_depth=6, max_bin=15, feature_fraction=0.2)
    env = dict(os.environ, FALCATA_DEBUG="diag")
    on = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            json.dumps(params),
            "auto,nonquant_deterministic:on,find_nonquant_thread:on,device_graph_indirect:on",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    off = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            json.dumps(params),
            "auto,nonquant_deterministic:on,find_nonquant_thread:on,device_graph_indirect:off",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    on_matches = re.findall(r"device_tree: complete depth=6 .*graph=1 hits=(\d+) misses=(\d+)", on.stderr)
    off_matches = re.findall(r"device_tree: complete depth=6 .*graph=1 hits=(\d+) misses=(\d+)", off.stderr)
    assert len(on_matches) == 25, on.stderr[-3000:]
    assert len(off_matches) == 25, off.stderr[-3000:]
    on_hits, on_misses = map(int, on_matches[-1])
    off_hits, off_misses = map(int, off_matches[-1])
    assert on_hits >= 15, (
        f"expected high graph reuse with indirect thread finder, got hits={on_hits} misses={on_misses}"
    )
    assert on_misses < off_misses, f"expected fewer misses with indirect: on={on_misses} vs off={off_misses}"
    assert "graphs off" not in on.stderr


@_REQUIRES_CUDA
@pytest.mark.parametrize("num_cat", [1, 20])
@pytest.mark.parametrize("feature_fraction", [1.0, 0.35])
def test_nonquant_thread_mixed_categorical_bit_identical_cuda(num_cat, feature_fraction):
    rng = np.random.default_rng(202 + num_cat)
    n, m = 8000, 260
    X = rng.standard_normal((n, m)).astype(np.float32)
    cat_cols = list(range(num_cat))
    for c in cat_cols:
        X[:, c] = rng.integers(0, 4 + (c % 10), size=n).astype(np.float32)
    X[:, num_cat : num_cat + 80] = np.where(rng.random((n, 80)) < 0.05, np.nan, X[:, num_cat : num_cat + 80])
    cat_signal = (X[:, 0] == 1).astype(np.float32) - (X[:, num_cat - 1] == 2).astype(np.float32)
    y = (cat_signal + 0.3 * np.nan_to_num(X[:, num_cat : num_cat + 16]).sum(axis=1) + rng.standard_normal(n)).astype(
        np.float32
    )
    params = _base_params(
        num_leaves=63,
        max_depth=6,
        feature_fraction=feature_fraction,
    )
    _assert_thread_parity(params, X, y, rounds=10, categorical_feature=cat_cols)


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    "reg_params",
    [
        {"lambda_l1": 1.0},
        {"path_smooth": 10.0},
        {"lambda_l1": 1.0, "path_smooth": 5.0},
        {"max_delta_step": 1.0},
        {"lambda_l1": 1.0, "path_smooth": 5.0, "max_delta_step": 1.0},
        {"lambda_l1": 2.0, "path_smooth": 8.0, "max_delta_step": 0.5, "boost_from_average": False},
    ],
)
@pytest.mark.parametrize(("max_depth", "num_leaves"), [(6, 63), (-1, 63)])
def test_nonquant_thread_regularization_bit_identical_cuda(reg_params, max_depth, num_leaves):
    rng = np.random.default_rng(303)
    n, m = 6000, 220
    X = rng.standard_normal((n, m)).astype(np.float32)
    X[:, :60] = np.where(rng.random((n, 60)) < 0.05, np.nan, X[:, :60])
    y = (10.0 + 3.0 * np.nan_to_num(X[:, :12]) @ rng.standard_normal(12) + rng.standard_normal(n)).astype(np.float32)
    params = _base_params(
        num_leaves=num_leaves,
        max_depth=max_depth,
        feature_fraction=0.5,
        **reg_params,
    )
    _assert_thread_parity(params, X, y, rounds=8)


@_REQUIRES_CUDA
def test_nonquant_thread_mixed_cat_with_l1_smooth_bit_identical_cuda():
    rng = np.random.default_rng(404)
    n, m = 6000, 220
    X = rng.standard_normal((n, m)).astype(np.float32)
    cat_cols = list(range(8))
    for c in cat_cols:
        X[:, c] = rng.integers(0, 6 + (c % 5), size=n).astype(np.float32)
    X[:, 8:68] = np.where(rng.random((n, 60)) < 0.05, np.nan, X[:, 8:68])
    y = ((X[:, 0] == 2).astype(np.float32) + np.nan_to_num(X[:, 8:20]).sum(axis=1) + rng.standard_normal(n)).astype(
        np.float32
    )
    params = _base_params(
        num_leaves=63,
        max_depth=6,
        lambda_l1=1.0,
        path_smooth=5.0,
        max_delta_step=1.0,
        feature_fraction=0.6,
    )
    _assert_thread_parity(params, X, y, rounds=8, categorical_feature=cat_cols)


@_REQUIRES_CUDA
@pytest.mark.parametrize("zero_as_missing", [False, True])
@pytest.mark.parametrize(("max_depth", "num_leaves"), [(6, 63), (-1, 255)])
def test_nonquant_thread_missing_modes_and_shapes_bit_identical_cuda(zero_as_missing, max_depth, num_leaves):
    rng = np.random.default_rng(505)
    n, m = 8000, 240
    X = rng.standard_normal((n, m)).astype(np.float32)
    if zero_as_missing:
        X[rng.random((n, m)) < 0.4] = 0.0
    else:
        X[rng.random((n, m)) < 0.15] = np.nan
    y = (np.nan_to_num(X[:, :15]) @ rng.standard_normal(15) + rng.standard_normal(n)).astype(np.float32)
    params = _base_params(
        num_leaves=num_leaves,
        max_depth=max_depth,
        zero_as_missing=zero_as_missing,
        max_delta_step=1.5,
    )
    _assert_thread_parity(params, X, y, rounds=8)


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    ("reg_params", "num_cat", "check_cpu"),
    [
        ({"lambda_l1": 1.0}, 0, True),
        ({"path_smooth": 10.0}, 0, True),
        ({"lambda_l1": 1.0, "path_smooth": 5.0}, 0, True),
        ({"max_delta_step": 25.0}, 0, True),
        ({"lambda_l1": 1.0, "path_smooth": 5.0, "max_delta_step": 25.0}, 8, True),
        ({"max_delta_step": 1.0}, 0, False),
        ({"lambda_l1": 2.0, "path_smooth": 8.0, "max_delta_step": 0.5, "boost_from_average": False}, 0, False),
    ],
)
def test_nonquant_thread_per_leaf_smcount1_vs_cpu_bit_identical_cuda(reg_params, num_cat, check_cpu):
    """Force FindBestSplitsForLeafThreadKernel (via FALCATA_DEBUG=smcount=1) and verify both
    the per-leaf thread kernel and block-kernel SplitGainBoundsF32 pruning match CPU bit-for-bit."""
    code = (
        "import hashlib, json, sys, numpy as np, falcata as flc\n"
        "cfg = json.loads(sys.argv[1])\n"
        "rng = np.random.default_rng(606 + cfg['num_cat'])\n"
        "n, m = 4000, 120\n"
        "X = rng.standard_normal((n, m)).astype(np.float32)\n"
        "cats = list(range(cfg['num_cat']))\n"
        "for c in cats:\n"
        "    X[:, c] = rng.integers(0, 6 + (c % 5), size=n).astype(np.float32)\n"
        "X[:, cfg['num_cat'] : cfg['num_cat'] + 30] = np.where(\n"
        "    rng.random((n, 30)) < 0.06, np.nan, X[:, cfg['num_cat'] : cfg['num_cat'] + 30]\n"
        ")\n"
        "cat_sig = (X[:, 0] == 2).astype(np.float32) if cfg['num_cat'] > 0 else 0.0\n"
        "y = (10.0 + cat_sig + 3.0 * np.nan_to_num(X[:, cfg['num_cat'] : cfg['num_cat'] + 12])\n"
        "     @ rng.standard_normal(12) + rng.standard_normal(n)).astype(np.float32)\n"
        "p = dict(cfg['params'])\n"
        "ds = flc.Dataset(X, label=y, params=p, categorical_feature=cats if cats else 'auto')\n"
        "b = flc.train(p, ds, num_boost_round=6)\n"
        "drop = ('cuda_plan', 'device_type', 'use_quantized_grad', 'quant_mode', 'num_threads')\n"
        "lines = [l for l in b.model_to_string().splitlines() if not any(k in l for k in drop)]\n"
        "print('MD5', hashlib.md5('\\n'.join(lines).encode()).hexdigest())\n"
        "pred = np.asarray(b.predict(X), dtype=np.float64)\n"
        "print('PRED_MD5', hashlib.md5(pred.tobytes()).hexdigest())\n"
    )
    cuda_base = _base_params(num_leaves=31, max_depth=5, feature_fraction=0.7, **reg_params)
    cpu_params = {
        "device_type": "cpu",
        "objective": "regression",
        "deterministic": True,
        "num_threads": 1,
        "min_data_in_leaf": 20,
        "learning_rate": 0.1,
        "seed": 42,
        "verbose": -1,
        "num_leaves": 31,
        "max_depth": 5,
        "feature_fraction": 0.7,
        **reg_params,
    }

    def _run_child(params, debug=None):
        env = dict(os.environ)
        env.pop("FALCATA_DEBUG", None)
        if debug is not None:
            env["FALCATA_DEBUG"] = debug
        r = subprocess.run(
            [sys.executable, "-c", code, json.dumps({"params": params, "num_cat": num_cat})],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        m_model = re.search(r"^MD5 (\w+)$", r.stdout, re.M)
        m_pred = re.search(r"^PRED_MD5 (\w+)$", r.stdout, re.M)
        assert m_model is not None, r.stdout + r.stderr
        assert m_pred is not None, r.stdout + r.stderr
        return m_model.group(1), m_pred.group(1)

    md5_thread_sm1, pred_thread_sm1 = _run_child(
        {**cuda_base, "cuda_plan": "auto,nonquant_deterministic:on,find_nonquant_thread:on"},
        debug="smcount=1",
    )
    md5_block_off, pred_block_off = _run_child(
        {**cuda_base, "cuda_plan": "auto,nonquant_deterministic:on,find_nonquant_thread:off"},
    )
    assert md5_thread_sm1 == md5_block_off, (
        f"model mismatch: thread(smcount=1)={md5_thread_sm1} block(off)={md5_block_off}"
    )
    assert pred_thread_sm1 == pred_block_off
    if check_cpu:
        _, pred_cpu = _run_child(cpu_params)
        assert pred_thread_sm1 == pred_cpu, f"0-ULP pred mismatch vs CPU: cuda={pred_thread_sm1} cpu={pred_cpu}"
