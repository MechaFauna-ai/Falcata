# coding: utf-8
"""Bit-identity and activation gate tests for cuda_plan key seq_eval_score.

When ``seq_eval_score:on`` (the default) and the dataset's row -> leaf map
(``num_data * 4`` bytes) exceeds the device L2 cache (or
``FALCATA_TEST_FORCE_SEQ_EVAL_SCORE=1`` is set), single-GPU non-bagged narrow
dense 8-bit numerical training skips writing ``cuda_data_index_to_leaf_index``
and evaluates the finished tree sequentially in row order directly from the
dense 8-bit row matrix with nodes and leaf values cached in shared memory.
Every tested configuration must produce an identical model ``md5`` to
``seq_eval_score:off``.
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


def _make_dataset(rows, cols, objective, seed=17, nan_rate=0.05, zero_rate=0.0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((rows, cols)).astype(np.float32)
    if zero_rate > 0.0:
        X[rng.random(X.shape) < zero_rate] = 0.0
    if nan_rate > 0.0:
        X[rng.random(X.shape) < nan_rate] = np.nan
    z = (
        np.nan_to_num(X[:, 0])
        + (0.6 * np.nan_to_num(X[:, 1]) * np.nan_to_num(X[:, -1]) if cols > 1 else 0.0)
        + 0.25 * rng.normal(size=rows)
    )
    if objective == "multiclass":
        y = np.digitize(z, [-0.8, 0.0, 0.8]).astype(np.float32)
    elif objective == "binary":
        y = (z > 0).astype(np.float32)
    else:
        y = z.astype(np.float32)
    return X, y


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    "case",
    [
        # Padded narrow widths (4B, 8B, 16B, 32B) with dense_vec_narrow forced on
        (4, "binary", 63, 6, "stochastic", "", {}, True, 0.05, 0.0),
        (8, "regression", 63, 6, "fixedpoint", "", {}, True, 0.05, 0.0),
        (13, "binary", 255, 8, "stochastic", "", {}, True, 0.05, 0.0),
        (28, "binary", 127, 7, "stochastic", "", {}, True, 0.05, 0.0),
        # Unpadded narrow widths (generic byte-stride kernel path)
        (13, "binary", 127, 7, "stochastic", "", {}, False, 0.05, 0.0),
        (23, "regression", 63, 6, "fixedpoint", "", {}, False, 0.05, 0.0),
        # Selective growth (R3 device + host fallback)
        (13, "binary", 31, -1, "stochastic", ",selective_r3_device:on", {}, True, 0.05, 0.0),
        (13, "binary", 31, -1, "stochastic", ",selective_r3_device:off", {}, True, 0.05, 0.0),
        (13, "regression", 127, -1, "fixedpoint", "", {}, False, 0.05, 0.0),
        # Host two-sync (device_tree:off) with final_map_only on and off
        (13, "binary", 63, 6, "stochastic", ",device_tree:off", {}, True, 0.05, 0.0),
        (13, "binary", 63, 6, "stochastic", ",final_map_only:off", {}, True, 0.05, 0.0),
        # Multiclass concurrent
        (13, "multiclass", 63, 6, "stochastic", "", {}, True, 0.05, 0.0),
        # Missing value handling: zero_as_missing, use_missing=False
        (13, "binary", 63, 6, "stochastic", "", {"zero_as_missing": True}, True, 0.0, 0.35),
        (13, "binary", 63, 6, "stochastic", "", {"use_missing": False}, True, 0.05, 0.0),
        # Feature sampling (feature_fraction < 1)
        (13, "binary", 63, 6, "stochastic", "", {"feature_fraction": 0.7}, False, 0.05, 0.0),
        # Stump trees (no valid split)
        (13, "binary", 63, 6, "stochastic", "", {"min_gain_to_split": 1e9}, True, 0.05, 0.0),
        # Global-memory node path (num_leaves > 1024, USE_SMEM=false)
        (13, "binary", 2047, 11, "stochastic", "", {"min_data_in_leaf": 2}, True, 0.05, 0.0),
        # Non-quantized training
        (13, "binary", 63, 6, "none", "", {"deterministic": True}, False, 0.05, 0.0),
        # DART boosting
        (13, "binary", 63, 6, "stochastic", "", {"boosting": "dart", "drop_rate": 0.2}, True, 0.05, 0.0),
    ],
)
def test_seq_eval_score_is_bit_identical_cuda(monkeypatch, case):
    """Verify seq_eval_score:on is bit-identical to seq_eval_score:off across flows and widths."""
    cols, objective, leaves, depth, quant, extra_plan, extra_params, force_narrow, nan_rate, zero_rate = case
    monkeypatch.setenv("FALCATA_TEST_FORCE_SEQ_EVAL_SCORE", "1")
    if force_narrow:
        monkeypatch.setenv("FALCATA_TEST_FORCE_DENSE_VEC_NARROW", "1")
    else:
        monkeypatch.delenv("FALCATA_TEST_FORCE_DENSE_VEC_NARROW", raising=False)
    X, y = _make_dataset(16007, cols, objective, nan_rate=nan_rate, zero_rate=zero_rate)
    params = {
        "device_type": "cuda",
        "objective": objective,
        "num_leaves": leaves,
        "max_depth": depth,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "max_bin": 255,
        "quant_mode": quant,
        "verbose": -1,
        "seed": 19,
        **extra_params,
    }
    if objective == "multiclass":
        params["num_class"] = 4
    on = _model_md5({**params, "cuda_plan": f"auto{extra_plan},seq_eval_score:on"}, X, y, 8)
    off = _model_md5({**params, "cuda_plan": f"auto{extra_plan},seq_eval_score:off"}, X, y, 8)
    assert on == off


@_REQUIRES_CUDA
def test_seq_eval_score_efb_bundled_is_bit_identical_cuda(monkeypatch):
    """Mutually exclusive sparse-zero columns (EFB bundled) must match seq_eval_score:off."""
    monkeypatch.setenv("FALCATA_TEST_FORCE_SEQ_EVAL_SCORE", "1")
    rng = np.random.default_rng(31)
    rows = 16000
    # 6 mutually exclusive sparse-zero features (bundled into 1-2 EFB columns) + 4 dense features
    X = np.zeros((rows, 10), dtype=np.float32)
    bucket = rng.integers(0, 6, size=rows)
    vals = rng.uniform(0.5, 5.0, size=rows).astype(np.float32)
    X[np.arange(rows), bucket] = vals
    X[:, 6:] = rng.standard_normal((rows, 4)).astype(np.float32)
    z = vals * (bucket - 2.5) + 0.5 * X[:, 6] - 0.3 * X[:, 7] + 0.2 * rng.normal(size=rows)
    y = (z > 0).astype(np.float32)
    params = {
        "device_type": "cuda",
        "objective": "binary",
        "num_leaves": 63,
        "max_depth": 6,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "max_bin": 255,
        "quant_mode": "stochastic",
        "verbose": -1,
        "seed": 19,
    }
    on = _model_md5({**params, "cuda_plan": "auto,seq_eval_score:on"}, X, y, 8)
    off = _model_md5({**params, "cuda_plan": "auto,seq_eval_score:off"}, X, y, 8)
    assert on == off


@_REQUIRES_CUDA
def test_seq_eval_score_refit_is_bit_identical_cuda(monkeypatch):
    """Refit after training with seq_eval_score:on must match seq_eval_score:off."""
    monkeypatch.setenv("FALCATA_TEST_FORCE_SEQ_EVAL_SCORE", "1")
    monkeypatch.setenv("FALCATA_TEST_FORCE_DENSE_VEC_NARROW", "1")
    X, y = _make_dataset(12000, 13, "binary")
    X2, y2 = _make_dataset(12000, 13, "binary", seed=99)
    base = {
        "device_type": "cuda",
        "objective": "binary",
        "num_leaves": 63,
        "max_depth": 6,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "max_bin": 255,
        "quant_mode": "stochastic",
        "verbose": -1,
        "seed": 19,
    }
    results = []
    for mode in ("on", "off"):
        p = {**base, "cuda_plan": f"auto,seq_eval_score:{mode}"}
        ds = flc.Dataset(X, label=y, params=p)
        b = flc.train(p, ds, num_boost_round=5)
        b_refit = b.refit(X2, y2, decay_rate=0.5)
        lines = [line for line in b_refit.model_to_string().splitlines() if "cuda_plan" not in line]
        results.append(hashlib.md5("\n".join(lines).encode()).hexdigest())
    assert results[0] == results[1]


_DIAG_PROBE = """
import sys
sys.path.insert(0, {here!r})
import falcata as flc
from test_cuda_seq_eval_score import _make_dataset

X, y = _make_dataset(16007, {cols}, "binary")
params = {{
    "device_type": "cuda",
    "objective": "binary",
    "num_leaves": 63,
    "max_depth": 6,
    "min_data_in_leaf": 10,
    "learning_rate": 0.1,
    "max_bin": 255,
    "quant_mode": "stochastic",
    "verbose": -1,
    "seed": 19,
    "cuda_plan": {plan!r},
    {extra}
}}
ds = flc.Dataset(X, label=y, params=params)
flc.train(params, ds, num_boost_round=3)
"""


def _run_diag_probe(cols, plan, force_seq, extra=""):
    code = _DIAG_PROBE.format(
        here=os.path.dirname(os.path.abspath(__file__)),
        cols=cols,
        plan=plan,
        extra=extra,
    )
    env = {**os.environ, "FALCATA_DEBUG": "diag"}
    if force_seq:
        env["FALCATA_TEST_FORCE_SEQ_EVAL_SCORE"] = "1"
        env["FALCATA_TEST_FORCE_DENSE_VEC_NARROW"] = "1"
    else:
        env.pop("FALCATA_TEST_FORCE_SEQ_EVAL_SCORE", None)
        env.pop("FALCATA_TEST_FORCE_DENSE_VEC_NARROW", None)
    res = subprocess.run(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        check=True,
        timeout=120,
    )
    return res.stdout


@_REQUIRES_CUDA
def test_seq_eval_score_diag_activation_cuda():
    """Verify FALCATA_DEBUG=diag confirms seq_eval_score engagement, key-off, natural L2 gate, and bagging gate."""
    out_on = _run_diag_probe(13, "auto,seq_eval_score:on", force_seq=True)
    assert "[hybrid-diag] seq_eval_score: active" in out_on, out_on
    assert "device_tree_final_all_map_branch: route=seq-eval" in out_on, out_on

    out_off = _run_diag_probe(13, "auto,seq_eval_score:off", force_seq=True)
    assert "seq_eval_score: active" not in out_off, out_off

    # Small dataset without force env var: natural L2 gate keeps seq_eval_score off.
    out_small = _run_diag_probe(13, "auto,seq_eval_score:on", force_seq=False)
    assert "seq_eval_score: active" not in out_small, out_small

    # Bagging: seq_eval_score cleanly declines.
    out_bag = _run_diag_probe(
        13, "auto,seq_eval_score:on", force_seq=True, extra='"bagging_fraction": 0.7, "bagging_freq": 1,'
    )
    assert "seq_eval_score: active" not in out_bag, out_bag
