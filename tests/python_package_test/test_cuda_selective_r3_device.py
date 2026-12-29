# coding: utf-8
"""Bit-identity and activation gate tests for cuda_plan key selective_r3_device.

Under ``selective_r3_device:on`` (the default), selective trees with ``num_leaves >= 16`` hand off
directly on-device from the dynamic R1 prefix into the captured two-level parallel R3 device loop.
Every tested configuration must produce an identical model ``md5`` to ``selective_r3_device:off``,
including tie-heavy discrete datasets where parallel R3's exact tie-break fallback must engage, and
tiny trees (``num_leaves < 16``) must keep the device R3 loop off.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import pytest

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)

_DIAG_RE = re.compile(r"selective_r3_device: complete .*?displaced=(\d+) resumes=(\d+) graph_hits=(\d+)")

_TRAIN = (
    "import hashlib, json, sys, numpy as np, falcata as flc\n"
    "d = np.load(sys.argv[1])\n"
    "p = json.loads(sys.argv[2])\n"
    "ds = flc.Dataset(d['X'], label=d['y'], params=p)\n"
    "ds.construct()\n"
    "b = flc.train(p, ds, num_boost_round=int(sys.argv[3]))\n"
    "md5 = hashlib.md5(b.model_to_string().split('\\nparameters:')[0].encode()).hexdigest()[:12]\n"
    "print(json.dumps({'md5': md5, 'trees': b.num_trees()}))\n"
)


def _run_diag(X, y, params, rounds):
    with tempfile.TemporaryDirectory() as tmp:
        data_path = os.path.join(tmp, "data.npz")
        np.savez(data_path, X=np.ascontiguousarray(X), y=np.ascontiguousarray(y))
        env = {k: v for k, v in os.environ.items() if k != "FALCATA_DEBUG"}
        env["FALCATA_DEBUG"] = "diag"
        proc = subprocess.run(
            [sys.executable, "-c", _TRAIN, data_path, json.dumps(params), str(rounds)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    matches = [_DIAG_RE.search(line) for line in proc.stderr.splitlines()]
    found = [m for m in matches if m is not None]
    stats = {
        "r3_complete": len(found),
        "displaced": sum(int(m.group(1)) for m in found),
        "resumes": sum(int(m.group(2)) for m in found),
        "graph_hits": max((int(m.group(3)) for m in found), default=0),
        "pack_gh_active": "partition_pack_gh: active" in proc.stderr,
    }
    return info["md5"], info["trees"], stats


def _make_dataset(kind):
    rng = np.random.default_rng(2026)
    if kind == "continuous":
        X = rng.standard_normal((24000, 16)).astype(np.float32)
        z = X[:, 0] * X[:, 1] + 0.7 * np.sin(X[:, 2]) - 0.5 * X[:, 3]
        y = (z + rng.normal(0.0, 0.5, size=len(X))).astype(np.float32)
        return X, y
    if kind == "binary":
        X = rng.standard_normal((24000, 16)).astype(np.float32)
        z = X[:, 0] * X[:, 1] + 0.6 * np.sin(X[:, 2]) - 0.5 * X[:, 3]
        y = (z + rng.normal(0.0, 0.6, size=len(X)) > 0.0).astype(np.float32)
        return X, y
    if kind == "multiclass":
        X = rng.standard_normal((16000, 14)).astype(np.float32)
        logits = np.stack(
            [
                X[:, 0] + 0.5 * X[:, 1],
                -X[:, 0] + 0.5 * X[:, 2],
                X[:, 2] - 0.6 * X[:, 3],
                -X[:, 1] + 0.6 * X[:, 3],
            ],
            axis=1,
        )
        y = np.argmax(logits + rng.normal(0.0, 0.4, size=logits.shape), axis=1).astype(np.float32)
        return X, y
    if kind == "tie_mirror":
        half = 10000
        Xh = rng.integers(0, 8, size=(half, 10)).astype(np.float32)
        yh = (5.0 + Xh[:, 1] + Xh[:, 2] * (Xh[:, 3] > 3) + rng.normal(0.0, 0.5, size=half)).astype(np.float32)
        Xh[:, 0] = 0.0
        X2 = Xh.copy()
        X2[:, 0] = 1.0
        return np.vstack([Xh, X2]), np.concatenate([yh, -yh])
    if kind == "tie_binary":
        X = rng.integers(0, 2, size=(18000, 14)).astype(np.float32)
        y = ((X[:, 0] + X[:, 1] + X[:, 2] + X[:, 3]) % 2).astype(np.float32)
        return X, y
    if kind == "tie_quant3":
        X = rng.integers(0, 3, size=(20000, 12)).astype(np.float32)
        y = ((X[:, 0] == 1).astype(np.float32) - (X[:, 1] == 2).astype(np.float32)).astype(np.float32)
        return X, y
    raise ValueError(f"unknown kind: {kind}")


_CASES = [
    (
        "unbounded_255",
        "continuous",
        {
            "objective": "regression",
            "num_leaves": 255,
            "max_depth": -1,
            "max_bin": 63,
            "min_data_in_leaf": 10,
            "quant_mode": "stochastic",
        },
        8,
        True,
    ),
    (
        "budget_255_d12",
        "binary",
        {
            "objective": "binary",
            "num_leaves": 255,
            "max_depth": 12,
            "max_bin": 63,
            "min_data_in_leaf": 10,
            "quant_mode": "stochastic",
        },
        8,
        True,
    ),
    (
        "tie_mirror_255",
        "tie_mirror",
        {
            "objective": "regression",
            "num_leaves": 255,
            "max_depth": -1,
            "max_bin": 15,
            "min_data_in_leaf": 5,
            "quant_mode": "fixedpoint",
        },
        6,
        True,
    ),
    (
        "tie_binary_255",
        "tie_binary",
        {
            "objective": "regression",
            "num_leaves": 255,
            "max_depth": -1,
            "max_bin": 15,
            "min_data_in_leaf": 5,
            "quant_mode": "fixedpoint",
        },
        6,
        True,
    ),
    (
        "tie_quant3_255",
        "tie_quant3",
        {
            "objective": "regression",
            "num_leaves": 255,
            "max_depth": -1,
            "max_bin": 15,
            "min_data_in_leaf": 5,
            "quant_mode": "fixedpoint",
        },
        6,
        True,
    ),
    (
        "bagging_fixedpoint_255",
        "continuous",
        {
            "objective": "regression",
            "num_leaves": 255,
            "max_depth": -1,
            "max_bin": 63,
            "min_data_in_leaf": 10,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.75,
            "bagging_freq": 1,
            "quant_mode": "fixedpoint",
        },
        6,
        True,
    ),
    (
        "multiclass_255",
        "multiclass",
        {
            "objective": "multiclass",
            "num_class": 4,
            "num_leaves": 255,
            "max_depth": -1,
            "max_bin": 63,
            "min_data_in_leaf": 10,
            "lambda_l2": 1.0,
            "quant_mode": "stochastic",
        },
        4,
        True,
    ),
    (
        "unbounded_31",
        "continuous",
        {
            "objective": "regression",
            "num_leaves": 31,
            "max_depth": -1,
            "max_bin": 63,
            "min_data_in_leaf": 10,
            "quant_mode": "stochastic",
        },
        6,
        True,
    ),
    (
        "unbounded_63",
        "continuous",
        {
            "objective": "regression",
            "num_leaves": 63,
            "max_depth": -1,
            "max_bin": 63,
            "min_data_in_leaf": 10,
            "quant_mode": "stochastic",
        },
        6,
        True,
    ),
    (
        "unbounded_16",
        "continuous",
        {
            "objective": "regression",
            "num_leaves": 16,
            "max_depth": -1,
            "max_bin": 63,
            "min_data_in_leaf": 10,
            "quant_mode": "stochastic",
        },
        6,
        True,
    ),
    (
        "tiny_gate_off_15",
        "continuous",
        {
            "objective": "regression",
            "num_leaves": 15,
            "max_depth": -1,
            "max_bin": 63,
            "min_data_in_leaf": 10,
            "quant_mode": "stochastic",
        },
        6,
        False,
    ),
]


@_REQUIRES_CUDA
@pytest.mark.parametrize("extra_plan", ["", ",partition_pack_gh:on"])
def test_selective_r3_gap_copy_once_is_bit_identical_cuda(extra_plan):
    """gap_copy_once inside live device R3 must be bit-identical to gap_copy_once:off (including collapses)."""
    X, y = _make_dataset("continuous")
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "num_leaves": 31,
        "max_depth": -1,
        "max_bin": 63,
        "min_data_in_leaf": 10,
        "quant_mode": "stochastic",
        "verbose": -1,
        "metric": "None",
        "num_threads": 24,
        "seed": 42,
    }
    md5_on, trees_on, stats_on = _run_diag(
        X, y, {**base, "cuda_plan": f"auto,selective_r3_device:on,gap_copy_once:on{extra_plan}"}, 8
    )
    md5_off, trees_off, stats_off = _run_diag(
        X, y, {**base, "cuda_plan": f"auto,selective_r3_device:on,gap_copy_once:off{extra_plan}"}, 8
    )
    assert md5_on == md5_off
    assert trees_on == trees_off
    assert stats_on["r3_complete"] > 0
    assert stats_off["r3_complete"] > 0
    assert stats_on["displaced"] > 0
    if "partition_pack_gh:on" in extra_plan:
        assert stats_on["pack_gh_active"]
        assert stats_off["pack_gh_active"]


@_REQUIRES_CUDA
@pytest.mark.parametrize(("name", "kind", "extra", "rounds", "expect_r3"), _CASES, ids=[c[0] for c in _CASES])
def test_selective_r3_device_bit_identity_and_activation_cuda(name, kind, extra, rounds, expect_r3):
    X, y = _make_dataset(kind)
    base = {
        "device_type": "cuda",
        "verbose": -1,
        "metric": "None",
        "num_threads": 24,
        "seed": 42,
        **extra,
    }
    md5_off, trees_off, stats_off = _run_diag(X, y, {**base, "cuda_plan": "auto,selective_r3_device:off"}, rounds)
    md5_on, trees_on, stats_on = _run_diag(X, y, {**base, "cuda_plan": "auto,selective_r3_device:on"}, rounds)
    assert md5_on == md5_off, f"{name}: md5 mismatch on={md5_on} off={md5_off}"
    assert trees_on == trees_off
    assert stats_off["r3_complete"] == 0, f"{name}: selective_r3_device fired with key off ({stats_off})"
    if expect_r3:
        assert stats_on["r3_complete"] > 0, f"{name}: expected selective_r3_device: complete diag lines, got 0"
        if "feature_fraction" not in extra:
            assert stats_on["graph_hits"] > 0, f"{name}: expected CUDA graph replay hits, got {stats_on}"
        if name in ("unbounded_255", "bagging_fixedpoint_255", "multiclass_255"):
            assert stats_on["displaced"] > 0, f"{name}: expected displaced splits, got {stats_on}"
        if name in ("tie_binary_255", "tie_quant3_255"):
            assert stats_on["resumes"] > 0, f"{name}: expected exact tie-break resumes, got {stats_on}"
    else:
        assert stats_on["r3_complete"] == 0, f"{name}: expected gate off for num_leaves<16, got {stats_on}"


_CAT_TRAIN = (
    "import hashlib, json, sys, numpy as np, falcata as flc\n"
    "d = np.load(sys.argv[1])\n"
    "p = json.loads(sys.argv[2])\n"
    "cats = [int(c) for c in d['cats']]\n"
    "ds = flc.Dataset(d['X'], label=d['y'], categorical_feature=cats if cats else 'auto', params=p)\n"
    "ds.construct()\n"
    "b = flc.train(p, ds, num_boost_round=int(sys.argv[3]))\n"
    "md5 = hashlib.md5(b.model_to_string().split('\\nparameters:')[0].encode()).hexdigest()[:12]\n"
    "pred_md5 = hashlib.md5(b.predict(d['X'][:256]).tobytes()).hexdigest()[:12]\n"
    "print(json.dumps({'md5': md5, 'pred_md5': pred_md5, 'trees': b.num_trees()}))\n"
)


def _run_cat_diag(X, y, cats, params, rounds, debug="diag"):
    with tempfile.TemporaryDirectory() as tmp:
        data_path = os.path.join(tmp, "data.npz")
        np.savez(data_path, X=np.ascontiguousarray(X), y=np.ascontiguousarray(y), cats=np.array(cats, dtype=np.int32))
        env = {k: v for k, v in os.environ.items() if k != "FALCATA_DEBUG"}
        env["FALCATA_DEBUG"] = debug
        proc = subprocess.run(
            [sys.executable, "-c", _CAT_TRAIN, data_path, json.dumps(params), str(rounds)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    matches = [_DIAG_RE.search(line) for line in proc.stderr.splitlines()]
    found = [m for m in matches if m is not None]
    return info, {
        "r3_complete": len(found),
        "displaced": sum(int(m.group(1)) for m in found),
        "graph_hits": max((int(m.group(3)) for m in found), default=0),
        "device_masks": "[bynode-diag] device masks:" in proc.stderr,
        "stderr": proc.stderr,
    }


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    ("name", "use_cat", "extra", "debug"),
    [
        ("cat_multi_63", True, {"num_leaves": 63, "max_cat_to_onehot": 1, "max_cat_threshold": 64}, "diag"),
        ("cat_onehot_63", True, {"num_leaves": 63, "max_cat_to_onehot": 256}, "diag"),
        ("bynode_05_63", False, {"num_leaves": 63, "feature_fraction_bynode": 0.5}, "diag"),
        (
            "bynode_bylevel_63",
            False,
            {"num_leaves": 63, "feature_fraction_bynode": 0.5, "feature_fraction_bylevel": 0.75},
            "diag",
        ),
        (
            "cat_plus_bynode_63",
            True,
            {"num_leaves": 63, "feature_fraction_bynode": 0.5, "max_cat_to_onehot": 4},
            "diag",
        ),
        (
            "cat_plus_bynode_binary_127",
            True,
            {"objective": "binary", "num_leaves": 127, "feature_fraction_bynode": 0.6, "max_depth": 10},
            "diag",
        ),
        (
            "cat_plus_bynode_chunked",
            True,
            {"num_leaves": 127, "feature_fraction_bynode": 0.5, "min_data_in_leaf": 15},
            "diag,vramfree=2",
        ),
    ],
)
def test_selective_r3_categorical_and_bynode_cuda(name, use_cat, extra, debug):
    rng = np.random.default_rng(2027)
    n = 16000
    x_num = rng.standard_normal((n, 16)).astype(np.float32)
    cats = []
    if use_cat:
        c0 = rng.integers(0, 12, n).astype(np.float32)
        c1 = rng.integers(0, 33, n).astype(np.float32)
        c2 = rng.integers(0, 65, n).astype(np.float32)
        hi_vals = rng.choice(500_000, 120, replace=False)
        c3 = rng.choice(hi_vals, n).astype(np.float32)
        c3[rng.random(n) < 0.04] = np.nan
        X = np.column_stack([c0, c1, c2, c3, x_num]).astype(np.float32)
        cats = [0, 1, 2, 3]
        z = x_num[:, 0] + 0.5 * x_num[:, 1] * x_num[:, 2] + np.sin(c0) - 0.4 * (c1 % 5)
    else:
        X = x_num
        z = x_num[:, 0] + 0.5 * x_num[:, 1] * x_num[:, 2] + 0.4 * np.sin(x_num[:, 3])
    y = (z + rng.normal(0.0, 0.4, size=n)).astype(np.float32)
    if extra.get("objective") == "binary":
        y = (y > 0.0).astype(np.float32)
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "max_depth": -1,
        "max_bin": 63,
        "min_data_in_leaf": 10,
        "quant_mode": "stochastic",
        "verbose": -1,
        "metric": "None",
        "num_threads": 24,
        "seed": 42,
        **extra,
    }
    info_host, _ = _run_cat_diag(X, y, cats, {**base, "cuda_plan": "auto,device_levels:off"}, 6, debug="diag")
    info_r3off, stats_r3off = _run_cat_diag(
        X, y, cats, {**base, "cuda_plan": "auto,selective_r3_device:off"}, 6, debug=debug
    )
    info_on, stats_on = _run_cat_diag(X, y, cats, {**base, "cuda_plan": "auto"}, 6, debug=debug)
    assert info_on["md5"] == info_r3off["md5"] == info_host["md5"], f"{name}: {info_on} vs {info_r3off} vs {info_host}"
    assert info_on["pred_md5"] == info_host["pred_md5"]
    assert stats_r3off["r3_complete"] == 0
    assert stats_on["r3_complete"] > 0, f"{name}: expected selective_r3_device to engage\n{stats_on['stderr'][-2000:]}"
    if "feature_fraction_bynode" in extra:
        assert stats_on["device_masks"], f"{name}: expected device bynode masks"
    if "vramfree=" in debug:
        assert any("chunks of" in line and "1 chunks of" not in line for line in stats_on["stderr"].splitlines()), (
            f"{name}: expected multi-chunk plan\n{stats_on['stderr'][-2000:]}"
        )
    assert "device_levels: host fallback" not in stats_on["stderr"]


@_REQUIRES_CUDA
def test_selective_cat_reset_to_host_level_loop_and_bynode_graph_reuse_cuda():
    """Verify (1) reset_parameter from selective categorical to depth-limited host level loop resizes
    cuda_batch_cat_lens_ / cuda_batch_cat_bitset_ cleanly, and (2) bynode with selective_r3_device:off
    keeps CUDA graph hits across trees without host-tail level_node_max_tasks_ churn."""
    rng = np.random.default_rng(3031)
    n = 10000
    x_num = rng.standard_normal((n, 16)).astype(np.float32)
    c0 = rng.integers(0, 20, n).astype(np.float32)
    c1 = rng.integers(0, 50, n).astype(np.float32)
    X = np.column_stack([c0, c1, x_num]).astype(np.float32)
    y = (x_num[:, 0] + np.sin(c0) - 0.5 * (c1 % 7) + 0.3 * rng.standard_normal(n)).astype(np.float32)

    # (1) Reset selective categorical -> depth-limited host level loop (device_bynode_masks:off)
    def _run_reset(plan):
        p = {
            "device_type": "cuda",
            "objective": "regression",
            "num_leaves": 31,
            "max_depth": -1,
            "max_cat_to_onehot": 1,
            "quant_mode": "stochastic",
            "verbose": -1,
            "seed": 11,
            "cuda_plan": plan,
        }
        ds = flc.Dataset(X, label=y, categorical_feature=[0, 1], params=p).construct()
        b = flc.Booster(p, ds)
        for _ in range(3):
            b.update()
        # Switch to depth-limited with bynode (and device_bynode_masks:off -> host level loop ApplyLevelBatched)
        b.reset_parameter({"max_depth": 4, "num_leaves": 15, "feature_fraction_bynode": 0.5})
        for _ in range(3):
            b.update()
        return hashlib.md5(b.model_to_string().split("\nparameters:")[0].encode()).hexdigest()[:12]

    assert _run_reset("auto,device_bynode_masks:off") == _run_reset("auto,device_levels:off")

    # (2) Bynode with selective_r3_device:off (host tail) must keep CUDA graph hits and never disable graphs
    p_bynode = {
        "device_type": "cuda",
        "objective": "regression",
        "num_leaves": 63,
        "max_depth": -1,
        "min_data_in_leaf": 10,
        "feature_fraction_bynode": 0.5,
        "quant_mode": "stochastic",
        "verbose": -1,
        "metric": "None",
        "seed": 17,
        "cuda_plan": "auto,selective_r3_device:off",
    }
    _, stats = _run_cat_diag(X, y, [0, 1], p_bynode, 14, debug="diag")
    assert "graphs off" not in stats["stderr"], stats["stderr"][-2000:]
    assert re.search(r"graph_hits=[1-9]\d*", stats["stderr"]), stats["stderr"][-2000:]
