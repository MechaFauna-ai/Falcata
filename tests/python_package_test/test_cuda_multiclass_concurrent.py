# coding: utf-8
"""Single-thread multi-stream concurrent multiclass GBDT rounds on CUDA (cuda_plan key multiclass_concurrent).

Verifies exact bit-identity (tree_md5) between ``multiclass_concurrent:on`` and ``multiclass_concurrent:off``
across feature subsampling, multi-wave class counts (C > 8 with quant_ef), selective unbounded growth,
bynode feature subsampling (both keyed and legacy ``level_bynode_masks:off``), validation scoring +
multi_logloss, reset_parameter LR schedules, mode transition to bagging with quant_ef residuals, stump
(1-leaf) trees, skipped classes, and categorical features, plus an observable ``FALCATA_DEBUG=diag``
engagement check.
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

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _strip_parameters(model_str):
    out, skip = [], False
    for line in model_str.splitlines():
        if line.startswith("parameters:"):
            skip = True
        if not skip:
            out.append(line)
        if line.startswith("end of parameters"):
            skip = False
    return "\n".join(out)


def _md5(booster):
    return hashlib.md5(_strip_parameters(booster.model_to_string()).encode()).hexdigest()


def _make_multiclass_data(rows=24000, features=32, seed=12345):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((rows, features), dtype=np.float32)
    logits = X[:, :12] * 0.7 + rng.normal(0, 0.3, size=(rows, 12)).astype(np.float32)
    y7 = np.argmax(logits[:, :7], axis=1).astype(np.float32)
    y12 = np.argmax(logits, axis=1).astype(np.float32)
    return X, y7, y12


def _train_arm(
    X,
    y,
    base_params,
    plan,
    *,
    rounds=10,
    valid=None,
    cat_features="auto",
    reset_lr=False,
    extra_callbacks=None,
):
    params = {
        "device_type": "cuda",
        "verbose": -1,
        "num_threads": 8,
        **base_params,
        "cuda_plan": plan,
    }
    ds = flc.Dataset(
        np.ascontiguousarray(X),
        label=y,
        params=params,
        categorical_feature=cat_features,
    )
    valid_sets = []
    evals_result = {}
    callbacks = []
    if valid is not None:
        Xv, yv = valid
        dv = flc.Dataset(
            np.ascontiguousarray(Xv),
            label=yv,
            reference=ds,
            params=params,
            categorical_feature=cat_features,
        )
        valid_sets = [dv]
        callbacks.append(flc.record_evaluation(evals_result))
    if reset_lr:
        callbacks.append(flc.reset_parameter(learning_rate=lambda i: 0.1 if i < rounds // 2 else 0.05))
    if extra_callbacks:
        callbacks.extend(extra_callbacks)
    bst = flc.train(params, ds, num_boost_round=rounds, valid_sets=valid_sets, callbacks=callbacks)
    return _md5(bst), evals_result


def _plan(on, *, nonquant_det=False, extra=()):
    parts = ["auto"]
    if nonquant_det:
        parts.append("nonquant_deterministic:on")
    parts.extend(extra)
    parts.append(f"multiclass_concurrent:{'on' if on else 'off'}")
    return ",".join(parts)


BASE7 = {
    "objective": "multiclass",
    "num_class": 7,
    "learning_rate": 0.1,
    "num_leaves": 63,
    "max_depth": 6,
    "max_bin": 255,
    "lambda_l2": 1.0,
    "seed": 42,
}


@pytest.mark.parametrize("quant_mode", ["stochastic", "fixedpoint", "none"])
def test_feature_fraction_depth6_bit_identical(quant_mode):
    X, y7, _ = _make_multiclass_data()
    params = {**BASE7, "feature_fraction": 0.7, "quant_mode": quant_mode}
    nonquant_det = quant_mode == "none"
    md5_off, _ = _train_arm(X, y7, params, _plan(False, nonquant_det=nonquant_det))
    md5_on, _ = _train_arm(X, y7, params, _plan(True, nonquant_det=nonquant_det))
    assert md5_on == md5_off


@pytest.mark.parametrize("quant_mode", ["fixedpoint", "stochastic", "none"])
def test_multiwave_12class_bit_identical(quant_mode):
    X, _, y12 = _make_multiclass_data()
    params = {**BASE7, "num_class": 12, "quant_mode": quant_mode}
    nonquant_det = quant_mode == "none"
    md5_off, _ = _train_arm(X, y12, params, _plan(False, nonquant_det=nonquant_det))
    md5_on, _ = _train_arm(X, y12, params, _plan(True, nonquant_det=nonquant_det))
    assert md5_on == md5_off


@pytest.mark.parametrize("feature_fraction", [1.0, 0.7])
def test_selective_unbounded_bit_identical(feature_fraction):
    X, y7, _ = _make_multiclass_data()
    params = {
        **BASE7,
        "num_leaves": 63,
        "max_depth": -1,
        "feature_fraction": feature_fraction,
        "quant_mode": "stochastic",
    }
    md5_off, _ = _train_arm(X, y7, params, _plan(False))
    md5_on, _ = _train_arm(X, y7, params, _plan(True))
    assert md5_on == md5_off


def test_bynode_feature_fraction_bit_identical():
    X, y7, _ = _make_multiclass_data()
    params = {**BASE7, "feature_fraction_bynode": 0.7, "quant_mode": "fixedpoint"}
    md5_off, _ = _train_arm(X, y7, params, _plan(False))
    md5_on, _ = _train_arm(X, y7, params, _plan(True))
    assert md5_on == md5_off


def test_level_bynode_masks_off_bit_identical():
    X, y7, _ = _make_multiclass_data()
    params = {**BASE7, "feature_fraction_bynode": 0.7, "quant_mode": "fixedpoint"}
    md5_off, _ = _train_arm(X, y7, params, _plan(False, extra=("level_bynode_masks:off",)))
    md5_on, _ = _train_arm(X, y7, params, _plan(True, extra=("level_bynode_masks:off",)))
    assert md5_on == md5_off


def test_valid_sets_multi_logloss_bit_identical():
    X, y7, _ = _make_multiclass_data()
    params = {**BASE7, "metric": "multi_logloss", "quant_mode": "fixedpoint"}
    md5_off, ev_off = _train_arm(X[:18000], y7[:18000], params, _plan(False), valid=(X[18000:], y7[18000:]))
    md5_on, ev_on = _train_arm(X[:18000], y7[:18000], params, _plan(True), valid=(X[18000:], y7[18000:]))
    assert md5_on == md5_off
    assert ev_on.keys() == ev_off.keys()
    for ds_k in ev_off:
        assert ev_on[ds_k].keys() == ev_off[ds_k].keys()
        for m_k in ev_off[ds_k]:
            np.testing.assert_allclose(ev_on[ds_k][m_k], ev_off[ds_k][m_k], rtol=1e-12, atol=1e-12)


def test_reset_parameter_lr_schedule_bit_identical():
    X, y7, _ = _make_multiclass_data()
    params = {**BASE7, "quant_mode": "fixedpoint"}
    md5_off, _ = _train_arm(X, y7, params, _plan(False), reset_lr=True)
    md5_on, _ = _train_arm(X, y7, params, _plan(True), reset_lr=True)
    assert md5_on == md5_off


def test_reset_config_to_bagging_preserves_quant_ef_bit_identical():
    """Concurrent fixedpoint + quant_ef -> ResetConfig enabling bagging mid-run must match serial bit-for-bit."""
    X, y7, _ = _make_multiclass_data()
    params = {**BASE7, "quant_mode": "fixedpoint"}

    def _enable_bagging(env):
        if env.iteration == 4:
            env.model.reset_parameter({"bagging_fraction": 0.7, "bagging_freq": 1})

    md5_off, _ = _train_arm(X, y7, params, _plan(False), rounds=10, extra_callbacks=[_enable_bagging])
    md5_on, _ = _train_arm(X, y7, params, _plan(True), rounds=10, extra_callbacks=[_enable_bagging])
    assert md5_on == md5_off


def test_stump_trees_bit_identical():
    """High min_gain_to_split forces 1-leaf stumps -> AsConstantTree path without D2D race."""
    X, y7, _ = _make_multiclass_data()
    params = {**BASE7, "quant_mode": "fixedpoint", "min_gain_to_split": 1e6}
    md5_off, _ = _train_arm(X, y7, params, _plan(False), rounds=4)
    md5_on, _ = _train_arm(X, y7, params, _plan(True), rounds=4)
    assert md5_on == md5_off


def _empty_classes(y, empty, num_class=7):
    """y with the rows of the empty classes moved to the next class that keeps its rows."""
    y = y.copy()
    for c in empty:
        target = next(t % num_class for t in range(c + 1, c + num_class) if t % num_class not in empty)
        y[y == c] = target
    return y


@pytest.mark.parametrize("empty", [(0,), (3,), (6,), (0, 3)])
def test_skipped_class_bit_identical(empty):
    """Empty class (class_need_train_[c] == false) with fixedpoint + shared quant_ef residuals.

    Every tree must use its own class's residuals: the discretizer counter skips the empty class, so counter %
    num_class names another class from the second round on."""
    X, y7, _ = _make_multiclass_data()
    y_skip = _empty_classes(y7, empty)
    params = {**BASE7, "quant_mode": "fixedpoint"}
    md5_off, _ = _train_arm(X, y_skip, params, _plan(False), rounds=10)
    md5_on, _ = _train_arm(X, y_skip, params, _plan(True), rounds=10)
    assert md5_on == md5_off


@pytest.mark.parametrize("empty", [(0,), (3,), (0, 3)])
@pytest.mark.parametrize(
    "extra", [{}, {"tree_growth": "oblivious"}, {"boosting": "rf", "bagging_fraction": 0.7, "bagging_freq": 1}]
)
@pytest.mark.parametrize("batched", [True, False])
def test_empty_class_leaves_other_classes_unchanged(empty, extra, batched):
    """One-vs-all classes train independently, so a model with empty classes must hold the trees of the model that
    does not know those classes. On/off comparisons miss a fault that both paths share; this one does not."""
    X, y7, _ = _make_multiclass_data()
    y = _empty_classes(y7, empty)
    kept = [c for c in range(7) if c not in empty]
    plan = _plan(batched, extra=() if batched else ("forest_batched:off",))
    params = {**BASE7, "objective": "multiclassova", "quant_mode": "fixedpoint", "device_type": "cuda"}
    params.update(extra, verbose=-1, cuda_plan=plan)

    def trees(label, num_class):
        booster = flc.train({**params, "num_class": num_class}, flc.Dataset(X, label=label), num_boost_round=10)
        blocks = _strip_parameters(booster.model_to_string()).split("end of trees")[0].split("\nTree=")[1:]
        return [block.split("\n", 1)[1].strip() for block in blocks]

    full = trees(y, 7)
    compact = trees(np.searchsorted(kept, y).astype(np.float32), len(kept))
    assert [full[r * 7 + c] for r in range(10) for c in kept] == compact


def test_categorical_multiclass_bit_identical():
    rng = np.random.default_rng(777)
    X, y7, _ = _make_multiclass_data()
    X_cat = X.copy()
    X_cat[:, 0] = rng.integers(0, 12, size=X.shape[0]).astype(np.float32)
    X_cat[:, 1] = rng.integers(0, 8, size=X.shape[0]).astype(np.float32)
    params = {**BASE7, "quant_mode": "fixedpoint"}
    md5_off, _ = _train_arm(X_cat, y7, params, _plan(False), cat_features=[0, 1])
    md5_on, _ = _train_arm(X_cat, y7, params, _plan(True), cat_features=[0, 1])
    assert md5_on == md5_off


def _categorical_multiclass_data(num_class, seed=777):
    rng = np.random.default_rng(seed)
    X, y7, y12 = _make_multiclass_data()
    X_cat = X.copy()
    X_cat[:, 0] = rng.integers(0, 12, size=X.shape[0]).astype(np.float32)
    X_cat[:, 1] = rng.integers(0, 8, size=X.shape[0]).astype(np.float32)
    return X_cat, (y7 if num_class == 7 else y12)


@pytest.mark.parametrize("quant_mode", ["fixedpoint", "stochastic"])
def test_multiwave_categorical_12class_valid_bit_identical(quant_mode):
    """num_class=12 > 8 streams: a slot's next wave reuses its categorical arena while the previous tree's
    retained inner bitsets are copied out; validation scoring reads those copies (AddPredictionToScore)."""
    X, y = _categorical_multiclass_data(12)
    params = {**BASE7, "num_class": 12, "quant_mode": quant_mode, "metric": "multi_logloss"}
    arms = {}
    for on in (False, True):
        arms[on] = _train_arm(
            X[:18000], y[:18000], params, _plan(on), valid=(X[18000:], y[18000:]), cat_features=[0, 1]
        )
    (md5_off, ev_off), (md5_on, ev_on) = arms[False], arms[True]
    assert md5_on == md5_off
    assert ev_on.keys() == ev_off.keys()
    for ds_k in ev_off:
        for m_k in ev_off[ds_k]:
            # 1-ulp metric reduction noise is tolerated (as above); a wrong retained bitset misroutes rows
            np.testing.assert_allclose(ev_on[ds_k][m_k], ev_off[ds_k][m_k], rtol=1e-12, atol=1e-12)


_DIAG_CHILD = r"""
import hashlib, json, sys
import numpy as np
import falcata as flc
cfg = json.loads(sys.argv[1])
rng = np.random.default_rng(12345)
X = rng.standard_normal((12000, 24), dtype=np.float32)
logits = X[:, :7] * 0.7 + rng.normal(0, 0.3, size=(12000, 7)).astype(np.float32)
y = np.argmax(logits, axis=1).astype(np.float32)
ds = flc.Dataset(X, label=y, params=cfg["params"])
bst = flc.train(cfg["params"], ds, num_boost_round=6)
model = bst.model_to_string().split("\nparameters:")[0]
print(hashlib.md5(model.encode()).hexdigest())
"""


def _run_diag_child(plan):
    params = {
        "device_type": "cuda",
        "verbose": -1,
        "num_threads": 8,
        **BASE7,
        "quant_mode": "fixedpoint",
        "cuda_plan": plan,
    }
    env = os.environ.copy()
    env["FALCATA_DEBUG"] = "diag"
    res = subprocess.run(
        [sys.executable, "-c", _DIAG_CHILD, json.dumps({"params": params})],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    return res.stdout.strip().splitlines()[-1], res.stderr


def test_diag_observable_engagement_and_bit_identity():
    md5_on, stderr_on = _run_diag_child(_plan(True))
    md5_off, stderr_off = _run_diag_child(_plan(False))
    assert md5_on == md5_off
    m = re.search(r"\[multiclass-diag\] multiclass_concurrent: active=(\d+) slots=(\d+)", stderr_on)
    assert m is not None, stderr_on[-2000:]
    assert int(m.group(1)) == 7
    assert int(m.group(2)) >= 2
    assert "[multiclass-diag]" not in stderr_off, stderr_off[-2000:]


def _run_oblivious_diag_child(params, extra_env=None):
    env = os.environ.copy()
    env["FALCATA_DEBUG"] = "diag"
    if extra_env:
        env.update(extra_env)
    res = subprocess.run(
        [sys.executable, "-c", _DIAG_CHILD, json.dumps({"params": params})],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    return res.stderr


_ENV_MD5_CHILD = r"""
import hashlib, json, sys
import numpy as np
import falcata as flc

cfg = json.loads(sys.argv[1])
rng = np.random.RandomState(cfg["seed"])
X = rng.randn(cfg["rows"], cfg["features"]).astype(np.float32)
n_cls = cfg["params"]["num_class"]
if cfg.get("binary"):
    y = (X[:, 0] - 0.5 * X[:, 1] + 0.2 * rng.randn(cfg["rows"]) > 0).astype(np.float32)
else:
    logits = np.stack([
        sum((c + 1) * 0.2 * X[:, (c * 3 + j) % cfg["features"]] for j in range(3))
        for c in range(n_cls)
    ], axis=1)
    y = np.argmax(logits + 0.1 * rng.randn(cfg["rows"], n_cls), axis=1).astype(np.int32)
params = dict(cfg["params"])
ds = flc.Dataset(X, label=y, params=params)
bst = flc.train(params, ds, num_boost_round=cfg["rounds"])
trees_only = bst.model_to_string().split("\nparameters:\n")[0]
print(hashlib.md5(trees_only.encode("utf-8")).hexdigest())
"""


def _train_md5_subprocess(params, rows, features, seed, rounds, extra_env=None, binary=False):
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    payload = {
        "params": params,
        "rows": rows,
        "features": features,
        "seed": seed,
        "rounds": rounds,
        "binary": binary,
    }
    res = subprocess.run(
        [sys.executable, "-c", _ENV_MD5_CHILD, json.dumps(payload)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    return res.stdout.strip().splitlines()[-1], res.stderr


@pytest.mark.parametrize("quant_mode", ["fixedpoint", "stochastic"])
@pytest.mark.parametrize("renew_leaf", [False, True])
def test_oblivious_multiclass_concurrent_bit_identical(quant_mode, renew_leaf):
    """Whole-device zero-sync oblivious trees engage concurrent streams and match :off bit-for-bit."""
    X, y7, _ = _make_multiclass_data(rows=6000, features=32, seed=4242)
    params = {
        **BASE7,
        "tree_growth": "oblivious",
        "max_depth": 6,
        "feature_fraction": 0.75,
        "feature_fraction_bynode": 0.75,
        "extra_trees": True,
        "path_smooth": 1.0,
        "max_delta_step": 0.5,
        "deterministic": True,
        "quant_mode": quant_mode,
        "quant_train_renew_leaf": renew_leaf,
    }
    md5_off, _ = _train_arm(X, y7, params, _plan(False), rounds=8)
    md5_on, _ = _train_arm(X, y7, params, _plan(True), rounds=8)
    assert md5_on == md5_off
    # Confirm CUDAMulticlassTrainer actually engaged concurrent streams for this config.
    stderr = _run_oblivious_diag_child(
        {
            "device_type": "cuda",
            "verbose": -1,
            "num_threads": 8,
            **params,
            "cuda_plan": _plan(True),
        }
    )
    m = re.search(r"\[multiclass-diag\] multiclass_concurrent: active=(\d+) slots=(\d+)", stderr)
    assert m is not None, stderr[-2000:]
    assert int(m.group(1)) == 7
    assert int(m.group(2)) >= 2


def test_oblivious_multiclass_concurrent_nonquant():
    """Non-quantized oblivious engages concurrent streams and matches serial predictions closely."""
    X, y7, _ = _make_multiclass_data(rows=6000, features=32, seed=4242)
    params = {
        **BASE7,
        "tree_growth": "oblivious",
        "max_depth": 6,
        "feature_fraction": 0.75,
        "extra_trees": True,
        "path_smooth": 1.0,
        "deterministic": False,
        "quant_mode": "none",
    }
    stderr = _run_oblivious_diag_child(
        {
            "device_type": "cuda",
            "verbose": -1,
            "num_threads": 8,
            **params,
            "cuda_plan": _plan(True),
        }
    )
    m = re.search(r"\[multiclass-diag\] multiclass_concurrent: active=(\d+) slots=(\d+)", stderr)
    assert m is not None, stderr[-2000:]
    assert int(m.group(1)) == 7
    assert int(m.group(2)) >= 2
    p_off = flc.train(
        {"device_type": "cuda", "verbose": -1, **params, "cuda_plan": _plan(False)},
        flc.Dataset(X, label=y7, params=params),
        num_boost_round=8,
    ).predict(X[:100])
    p_on = flc.train(
        {"device_type": "cuda", "verbose": -1, **params, "cuda_plan": _plan(True)},
        flc.Dataset(X, label=y7, params=params),
        num_boost_round=8,
    ).predict(X[:100])
    np.testing.assert_allclose(p_on, p_off, rtol=1e-4, atol=1e-4)


def test_oblivious_multiclass_multiwave_and_multichunk_bit_identical():
    """Verify 12-class multi-wave AND genuine multi-chunk (>128 MiB at F=260, depth=8) concurrency."""
    X, _, y12 = _make_multiclass_data(rows=4000, features=260, seed=9090)
    params = {
        **BASE7,
        "num_class": 12,
        "tree_growth": "oblivious",
        "max_depth": 8,
        "feature_fraction": 1.0,
        "deterministic": True,
        "quant_mode": "fixedpoint",
        "quant_train_renew_leaf": True,
    }
    md5_off, _ = _train_arm(X, y12, params, _plan(False), rounds=3)
    md5_on, _ = _train_arm(X, y12, params, _plan(True), rounds=3)
    assert md5_on == md5_off
    # Also confirm multi-wave engagement with forced small chunk budget.
    _, stderr = _train_md5_subprocess(
        {"device_type": "cuda", "verbose": -1, "num_threads": 8, **params, "cuda_plan": _plan(True)},
        rows=2000,
        features=64,
        seed=9090,
        rounds=2,
        extra_env={"FALCATA_DEBUG": "diag", "FALCATA_TEST_OBLIVIOUS_MAX_CHUNK_BYTES": "262144"},
    )
    m = re.search(r"\[multiclass-diag\] multiclass_concurrent: active=(\d+) slots=(\d+)", stderr)
    assert m is not None, stderr[-2000:]
    assert int(m.group(1)) == 12
    assert int(m.group(2)) >= 2


@pytest.mark.parametrize(
    ("case_name", "extra_params", "extra_env"),
    [
        (
            "fixedpoint_smooth_delta_bynode_multichunk_bag",
            {
                "quant_mode": "fixedpoint",
                "max_depth": 6,
                "path_smooth": 2.0,
                "max_delta_step": 0.1,
                "lambda_l1": 0.5,
                "extra_trees": True,
                "feature_fraction": 0.8,
                "feature_fraction_bynode": 0.75,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "quant_train_renew_leaf": True,
            },
            {"FALCATA_TEST_OBLIVIOUS_MAX_CHUNK_BYTES": "262144"},
        ),
        (
            "stochastic_early_stop_and_renew",
            {
                "quant_mode": "stochastic",
                "max_depth": 7,
                "min_data_in_leaf": 250,
                "path_smooth": 1.5,
                "max_delta_step": 0.25,
                "quant_train_renew_leaf": True,
            },
            {"FALCATA_TEST_OBLIVIOUS_MAX_CHUNK_BYTES": "131072"},
        ),
        (
            "stump_renew_leaf",
            {
                "quant_mode": "fixedpoint",
                "max_depth": 6,
                "min_gain_to_split": 1e9,
                "quant_train_renew_leaf": True,
            },
            {},
        ),
    ],
)
def test_oblivious_whole_device_matches_host_assisted_bit_identical(case_name, extra_params, extra_env):
    """Direct differential parity: whole-device path vs forced host-assisted reference path."""
    params = {
        "device_type": "cuda",
        "verbose": -1,
        "num_threads": 8,
        **BASE7,
        "tree_growth": "oblivious",
        "deterministic": True,
        "cuda_plan": _plan(False),
        **extra_params,
    }
    md5_whole, _ = _train_md5_subprocess(
        params,
        rows=3000,
        features=40,
        seed=777,
        rounds=5,
        extra_env={**extra_env, "FALCATA_TEST_OBLIVIOUS_FORCE_HOST": "0"},
    )
    md5_host, _ = _train_md5_subprocess(
        params,
        rows=3000,
        features=40,
        seed=777,
        rounds=5,
        extra_env={**extra_env, "FALCATA_TEST_OBLIVIOUS_FORCE_HOST": "1"},
    )
    assert md5_whole == md5_host, f"whole-device diverged from host-assisted on {case_name}"


def test_oblivious_multiclass_honest_skipped_per_column_bit_identical():
    """Honest multiclass oblivious with skipped per-column buffers uses slot-private column views."""
    params = {
        "device_type": "cuda",
        "verbose": -1,
        "num_threads": 8,
        **BASE7,
        "tree_growth": "oblivious",
        "max_depth": 5,
        "honest": True,
        "honest_ratio_leaf_examples": 0.5,
        "feature_fraction": 0.6,
        "deterministic": True,
        "quant_mode": "fixedpoint",
    }
    env = {"FALCATA_TEST_PER_COLUMN_MAX_BYTES": "1", "FALCATA_DEBUG": "diag"}
    md5_off, _ = _train_md5_subprocess(
        {**params, "cuda_plan": _plan(False)}, rows=3000, features=32, seed=5151, rounds=5, extra_env=env
    )
    md5_on, stderr_on = _train_md5_subprocess(
        {**params, "cuda_plan": _plan(True)}, rows=3000, features=32, seed=5151, rounds=5, extra_env=env
    )
    assert md5_on == md5_off
    m = re.search(r"\[multiclass-diag\] multiclass_concurrent: active=(\d+) slots=(\d+)", stderr_on)
    assert m is not None, stderr_on[-2000:]
    assert int(m.group(1)) == 7
    assert int(m.group(2)) >= 2


def test_oblivious_rf_forest_batched_bit_identical():
    """Batched RF oblivious preserves per-tree oblivious counters across groups and OOM rewind."""
    params_base = {
        "device_type": "cuda",
        "verbose": -1,
        "num_threads": 8,
        "objective": "binary",
        "num_class": 1,
        "boosting": "rf",
        "tree_growth": "oblivious",
        "max_depth": 5,
        "feature_fraction": 0.8,
        "feature_fraction_bynode": 0.7,
        "extra_trees": True,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "learning_rate": 0.1,
        "min_data_in_leaf": 20,
        "seed": 1337,
        "deterministic": True,
        "quant_mode": "fixedpoint",
    }
    md5_off, _ = _train_md5_subprocess(
        {**params_base, "cuda_plan": "auto,forest_batched:off"},
        rows=2000,
        features=24,
        seed=1337,
        rounds=10,
        binary=True,
    )
    md5_g4, _ = _train_md5_subprocess(
        {**params_base, "cuda_plan": "auto,forest_batched:on,forest_group:4"},
        rows=2000,
        features=24,
        seed=1337,
        rounds=10,
        binary=True,
    )
    md5_g8, _ = _train_md5_subprocess(
        {**params_base, "cuda_plan": "auto,forest_batched:on,forest_group:8"},
        rows=2000,
        features=24,
        seed=1337,
        rounds=10,
        binary=True,
    )
    md5_oom, _ = _train_md5_subprocess(
        {**params_base, "cuda_plan": "auto,forest_batched:on,forest_group:4"},
        rows=2000,
        features=24,
        seed=1337,
        rounds=10,
        binary=True,
        extra_env={"FALCATA_TEST_FOREST_OOM_GROUP": "0"},
    )
    assert md5_g4 == md5_off
    assert md5_g8 == md5_off
    assert md5_oom == md5_off
