# coding: utf-8
"""Non-quantized training on the complete device tree (FULL_DEVICE_PLAN P3 + cap lift).

Depth-limited non-quantized trees (any max_depth >= 1 with 2^max_depth <= num_leaves + 1; single GPU, scalar leaves,
no categorical features, no per-node masks) grow as the complete device tree: its levels construct with the
float-atomic kernels (the default) or, with the cuda_plan key nonquant_deterministic (opt-in since 1.2), in 64-bit
fixed point and convert in place, then run the non-quantized fix / subtract and level find on the level's live pairs,
using global bitonic select past depth 12 and pair chunking under tight VRAM. Budget-limited shapes keep the selective
one-sync flow; device_tree:off restores the one-sync flow everywhere.

With the key the device tree must be run-to-run deterministic (#122) and train the same model with its level graph
captured or enqueued directly; every bit-for-bit comparison here asks for the key. With or without it, every tree
reports `device_tree: complete`.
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

# the deterministic histograms, asked for by every comparison of two models bit for bit
_DET = "nonquant_deterministic:on"

# (name, objective, rows, cols, params, rounds)
_SHAPES = {
    "reg-63-6": ("regression", 20000, 30, {"num_leaves": 63, "max_depth": 6}, 20),
    "binary-1023-10": ("binary", 30000, 20, {"num_leaves": 1023, "max_depth": 10, "min_data_in_leaf": 2}, 6),
    "multiclass-31-5-bag": (
        "multiclass",
        20000,
        20,
        {"num_leaves": 31, "max_depth": 5, "num_class": 3, "bagging_fraction": 0.7, "bagging_freq": 1},
        8,
    ),
    "compact-255-8": ("regression", 12000, 200, {"num_leaves": 255, "max_depth": 8, "feature_fraction": 0.3}, 10),
    "deep-2047-11": ("regression", 40000, 20, {"num_leaves": 2047, "max_depth": 11, "min_data_in_leaf": 1}, 3),
    "deep-2048-11": ("regression", 40000, 20, {"num_leaves": 2048, "max_depth": 11, "min_data_in_leaf": 1}, 3),
    "deep-4095-12": ("regression", 40000, 20, {"num_leaves": 4095, "max_depth": 12, "min_data_in_leaf": 1}, 3),
    "deep-8191-13": ("regression", 60000, 20, {"num_leaves": 8191, "max_depth": 13, "min_data_in_leaf": 1}, 2),
    "fourbit-l1": ("regression", 20000, 20, {"num_leaves": 127, "max_depth": 7, "max_bin": 15, "objective": "l1"}, 10),
    # no split passes the gain floor: the root's classic search confirms the stump, as in the host flows
    "stump": ("regression", 20000, 30, {"num_leaves": 63, "max_depth": 6, "min_gain_to_split": 1e12}, 2),
}


def _data(objective, rows, cols, seed=11):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((rows, cols)).astype(np.float32)
    X[rng.random(X.shape) < 0.03] = np.nan
    t = np.nan_to_num(X[:, 0]) + 0.5 * np.nan_to_num(X[:, 1]) * np.nan_to_num(X[:, 2]) + 0.3 * rng.standard_normal(rows)
    if objective == "binary":
        return X, (t > 0).astype(np.float32)
    if objective == "multiclass":
        return X, np.digitize(t, [-0.5, 0.5]).astype(np.float32)
    return X, t.astype(np.float32)


def _params(name, plan="auto"):
    objective, _, _, extra, _ = _SHAPES[name]
    return {
        "device_type": "cuda",
        "objective": objective,
        "quant_mode": "none",
        "learning_rate": 0.1,
        "min_data_in_leaf": 5,
        "seed": 7,
        "verbose": -1,
        "cuda_plan": plan,
        **extra,
    }


def _md5(name, plan="auto"):
    objective, rows, cols, _, rounds = _SHAPES[name]
    X, y = _data(objective, rows, cols)
    params = _params(name, plan)
    booster = flc.train(params, flc.Dataset(X, label=y, params=params), num_boost_round=rounds)
    lines = [line for line in booster.model_to_string().splitlines() if "cuda_plan" not in line]
    return hashlib.md5("\n".join(lines).encode()).hexdigest()


def _subprocess(name, plan):
    """md5 and the FALCATA_DEBUG=diag lines of one training in a fresh process"""
    code = "import runpy,sys; print(runpy.run_path(sys.argv[1])['_md5'](sys.argv[2], sys.argv[3]))"
    result = subprocess.run(
        [sys.executable, "-c", code, __file__, name, plan],
        env=dict(os.environ, FALCATA_DEBUG="diag"),
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.splitlines()[-1], result.stderr


@_REQUIRES_CUDA
@pytest.mark.parametrize("name", sorted(_SHAPES))
def test_nonquant_device_tree_complete_and_deterministic_cuda(name):
    # three trainings in fresh processes with the key: every tree is a complete device tree, and the model is the same
    # each time
    runs = [_subprocess(name, f"auto,{_DET}") for _ in range(3)]
    md5s = {md5 for md5, _ in runs}
    assert len(md5s) == 1, f"{name}: {len(md5s)} different models in 3 trainings"
    rounds = _SHAPES[name][4] * (_SHAPES[name][3].get("num_class", 1))
    # the default plan's float-atomic levels grow the same complete device trees
    for diag in (runs[0][1], _subprocess(name, "auto")[1]):
        assert len(re.findall(r"device_tree: complete depth=", diag)) == rounds, diag[-3000:]
        assert not re.search(r"device_tree: fallback", diag), diag[-3000:]


@_REQUIRES_CUDA
@pytest.mark.parametrize("name", ["reg-63-6", "compact-255-8", "multiclass-31-5-bag", "deep-4095-12", "deep-8191-13"])
def test_nonquant_device_tree_graph_matches_enqueue_cuda(name):
    # the cached level graph (captured on a tree's first key, replayed after) and the direct enqueue: the same model
    assert _md5(name, f"auto,device_level_graph:off,{_DET}") == _md5(name, f"auto,{_DET}")


@_REQUIRES_CUDA
def test_nonquant_device_tree_off_takes_one_sync_cuda():
    # device_tree:off keeps the one-sync host flow; the removed graph_loop / graph_det keys are accepted and ignored
    # (a warning, silent under verbose=-1): the default plan's complete device tree
    _, diag = _subprocess("reg-63-6", "auto,device_tree:off")
    assert "device_tree: fallback (plan_off) route=one_sync" in diag, diag[-3000:]
    assert "device_tree: complete" not in diag
    removed, diag = _subprocess("reg-63-6", f"auto,graph_loop:off,graph_det:on,{_DET}")
    assert "device_tree: complete" in diag
    assert not re.search(r"device_tree: fallback", diag), diag[-3000:]
    assert removed == _subprocess("reg-63-6", f"auto,{_DET}")[0]


def _train_diag(params, rounds, X, y):
    """FALCATA_DEBUG=diag stderr and the training-set predictions of one training in a fresh process"""
    code = (
        "import json,sys,numpy as np,falcata as flc; p=json.loads(sys.argv[1]); d=np.load(sys.argv[2]);"
        "b=flc.train(p, flc.Dataset(d['X'], label=d['y'], params=p), num_boost_round=int(sys.argv[3]));"
        "np.save(sys.argv[4], b.predict(d['X']))"
    )
    base = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"nq_{os.getpid()}")
    np.savez(base + ".npz", X=X, y=y)
    try:
        result = subprocess.run(
            [sys.executable, "-c", code, json.dumps(params), base + ".npz", str(rounds), base + ".pred.npy"],
            env=dict(os.environ, FALCATA_DEBUG="diag"),
            capture_output=True,
            text=True,
            check=True,
        )
        pred = np.load(base + ".pred.npy")
    finally:
        for path in (base + ".npz", base + ".pred.npy"):
            if os.path.exists(path):
                os.remove(path)
    return result.stderr, pred


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    ("extra", "line"),
    [
        # a binding leaf budget: the selective one-sync flow
        ({"num_leaves": 40, "max_depth": 6}, "(nonquant_selective) route=selective_one_sync"),
        # per-node masks are drawn on the host
        ({"feature_fraction_bynode": 0.5}, "(bynode_host_masks) route=one_sync"),
    ],
)
def test_nonquant_device_tree_fallback_cuda(extra, line):
    X, y = _data("regression", 20000, 30)
    diag, _ = _train_diag({**_params("reg-63-6"), **extra}, 3, X, y)
    assert f"device_tree: fallback {line}\n" in diag, diag[-3000:]
    assert "device_tree: complete" not in diag


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    ("extra", "rows", "rounds"),
    [
        # formerly past depth 11 / 2047-leaf cap: now complete device_tree, exact match with one_sync
        ({"num_leaves": 2048, "max_depth": 11, "min_data_in_leaf": 1}, 40000, 3),
        ({"num_leaves": 4095, "max_depth": 12, "min_data_in_leaf": 1}, 40000, 3),
        # depth 13 exercises global bitonic select (> kDeviceTreeSharedSplits = 2048)
        ({"num_leaves": 8191, "max_depth": 13, "min_data_in_leaf": 1}, 60000, 2),
    ],
)
def test_nonquant_device_tree_deep_matches_one_sync_cuda(extra, rows, rounds):
    X, y = _data("regression", rows, 20)
    base = {**_params("reg-63-6", f"auto,{_DET}"), **extra}
    diag_dt, pred_dt = _train_diag(base, rounds, X, y)
    assert len(re.findall(r"device_tree: complete depth=", diag_dt)) == rounds, diag_dt[-3000:]
    assert "device_tree: fallback" not in diag_dt, diag_dt[-3000:]
    diag_off, pred_off = _train_diag({**base, "cuda_plan": f"auto,device_tree:off,{_DET}"}, rounds, X, y)
    assert "device_tree: complete" not in diag_off
    np.testing.assert_array_equal(pred_dt, pred_off)


@_REQUIRES_CUDA
def test_nonquant_device_tree_pair_chunking_cuda():
    """Tight VRAM caps trigger pair chunking on deep non-quantized device_tree with exact parity."""
    X, y = _data("regression", 40000, 20)
    params = {
        **_params("reg-63-6", f"auto,{_DET}"),
        "num_leaves": 4095,
        "max_depth": 12,
        "min_data_in_leaf": 1,
    }
    code = (
        "import json,sys,numpy as np,falcata as flc; p=json.loads(sys.argv[1]); d=np.load(sys.argv[2]);"
        "b=flc.train(p, flc.Dataset(d['X'], label=d['y'], params=p), num_boost_round=2);"
        "np.save(sys.argv[3], b.predict(d['X']))"
    )
    base_path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"nq_chunk_{os.getpid()}")
    np.savez(base_path + ".npz", X=X, y=y)
    try:
        r_full = subprocess.run(
            [sys.executable, "-c", code, json.dumps(params), base_path + ".npz", base_path + ".full.npy"],
            env=dict(os.environ, FALCATA_DEBUG="diag"),
            capture_output=True,
            text=True,
            check=True,
        )
        r_chunk = subprocess.run(
            [sys.executable, "-c", code, json.dumps(params), base_path + ".npz", base_path + ".chunk.npy"],
            env=dict(os.environ, FALCATA_DEBUG="diag,vramfree=16"),
            capture_output=True,
            text=True,
            check=True,
        )
        pred_full = np.load(base_path + ".full.npy")
        pred_chunk = np.load(base_path + ".chunk.npy")
    finally:
        for suffix in (".npz", ".full.npy", ".chunk.npy"):
            p = base_path + suffix
            if os.path.exists(p):
                os.remove(p)
    assert len(re.findall(r"device_tree: complete depth=12 ", r_full.stderr)) == 2, r_full.stderr[-3000:]
    m_full = re.search(r"device_tree: scratch estimate .*?(\d+) chunks of (\d+) pairs", r_full.stderr)
    assert m_full is not None, r_full.stderr[-3000:]
    assert int(m_full.group(1)) == 1, r_full.stderr[-3000:]
    assert len(re.findall(r"device_tree: complete depth=12 ", r_chunk.stderr)) == 2, r_chunk.stderr[-3000:]
    m = re.search(r"device_tree: scratch estimate .*?(\d+) chunks of (\d+) pairs", r_chunk.stderr)
    assert m is not None, r_chunk.stderr[-3000:]
    assert int(m.group(1)) > 1, r_chunk.stderr[-3000:]
    np.testing.assert_array_equal(pred_chunk, pred_full)


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    "extra",
    [
        # a binding leaf budget (selective one-sync), depth-limited and unbounded
        {"num_leaves": 40, "max_depth": 6},
        {"num_leaves": 40, "max_depth": -1},
        # deep depth-limited shape forced onto one-sync via device_tree:off
        {"num_leaves": 4095, "max_depth": 12, "min_data_in_leaf": 1, "cuda_plan": "auto,device_tree:off"},
        # the complete device tree switched off (one-sync)
        {"cuda_plan": "auto,device_tree:off"},
    ],
)
def test_nonquant_host_levels_construct_in_fixed_point_cuda(extra):
    """cuda_plan key nonquant_host_fixed (default on): the non-quantized levels the host launches construct in fixed
    point where the training's histograms are the fixed-point ones (here the key nonquant_deterministic), and train
    the model of the double-slot construct they took before (the key's off arm)."""
    X, y = _data("regression", 20000, 30)
    base = {**_params("reg-63-6"), **extra}
    plan = f"{base['cuda_plan']},{_DET}"
    diag_on, pred_on = _train_diag({**base, "cuda_plan": plan}, 3, X, y)
    diag_off, pred_off = _train_diag({**base, "cuda_plan": plan + ",nonquant_host_fixed:off"}, 3, X, y)
    assert "nonquant host level construct: fixed_point\n" in diag_on, diag_on[-3000:]
    assert "nonquant host level construct: double_slot\n" in diag_off, diag_off[-3000:]
    assert "device_tree: complete" not in diag_on
    np.testing.assert_array_equal(pred_on, pred_off)


@_REQUIRES_CUDA
def test_nonquant_host_fixed_leaves_float_atomic_trainings_alone_cuda():
    # without nonquant_deterministic, and nonquant_hist_cost off: the float-atomic histograms, whose host levels keep
    # the double-slot construct with the key on or off
    X, y = _data("regression", 20000, 30)
    base = {**_params("reg-63-6", "auto,nonquant_hist_cost:off"), "num_leaves": 40, "max_depth": 6}
    diag, pred = _train_diag(base, 3, X, y)
    assert "nonquant host level construct: double_slot\n" in diag, diag[-3000:]
    _, pred_off = _train_diag({**base, "cuda_plan": base["cuda_plan"] + ",nonquant_host_fixed:off"}, 3, X, y)
    np.testing.assert_array_equal(pred, pred_off)


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    "extra",
    [
        {"data_sample_strategy": "goss"},
        # sequential random-forest trees (forest_batched:off; slot groups keep their own loop, forest_slots)
        {"boosting": "rf", "bagging_fraction": 0.632, "bagging_freq": 1, "cuda_plan": "auto,forest_batched:off"},
        {"linear_tree": True},
    ],
)
def test_nonquant_device_tree_engages_cuda(extra):
    # GOSS, random forests and depth-limited linear trees grow as complete device trees too
    X, y = _data("regression", 20000, 30)
    params = {**_params("reg-63-6"), **extra}
    if params.get("linear_tree"):
        params["cuda_plan"] = f"auto,{_DET}"  # its two flows are compared bit for bit below
    rounds = 6
    diag, pred = _train_diag(params, rounds, X, y)
    assert len(re.findall(r"device_tree: complete depth=", diag)) == rounds, diag[-3000:]
    assert not re.search(r"device_tree: fallback", diag), diag[-3000:]
    if params.get("linear_tree"):
        # the linear leaf fit is a fixed-order reduction over each leaf's rows in partition order, and both flows
        # leave every leaf's rows in the same order: the one-sync flow's model is the same, coefficients included
        off_diag, off_pred = _train_diag({**params, "cuda_plan": f"auto,device_tree:off,{_DET}"}, rounds, X, y)
        assert "device_tree: complete" not in off_diag
        np.testing.assert_array_equal(pred, off_pred)
