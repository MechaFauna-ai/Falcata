# coding: utf-8
"""A random forest on CUDA grows the trees of several rounds concurrently (cuda_plan key forest_batched).

Under forest_batched (default on for boosting=rf on one CUDA device with the device objective) the booster grows the
class trees of one or more rounds at once, one tree per learner ("slot") and per host thread (CUDAForestTrainer). Each
tree gets what sequential training gives it, in tree order: its round's bag, its class's gradients, the next per-tree
feature_fraction sample of the booster learner's sampler and the tree counters of the bynode node keys and of the
stochastic rounding noise. The forest is therefore the forest of the sequential learner (key off), for every group
size (forest_group), and the readers of the scores (validation and training metrics, early stopping, rollback, a
parameter reset, continued training) see what they see without the key. Every case compares the models (parameter
block excepted), the predictions and the evaluation records with the key off.

Quantized training is run-to-run deterministic, so every quantized case compares md5s; without quantization the cases
use shapes whose fp64 level loop is run-to-run stable here (the graph loop off: forest slots never take it).
"""

import ctypes
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import falcata as flc
import falcata.libpath as flc_libpath

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)

OFF = "auto,forest_batched:off"
GROUPS = {
    "auto": "auto",
    "g1": "auto,forest_group:1",
    "g3": "auto,forest_group:3",
    "g40": "auto,forest_group:40",
}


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


def _data(kind, rows=30011, seed=3):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((rows, 16)).astype(np.float32)
    X[rng.random(X.shape) < 0.03] = np.nan
    z = np.nan_to_num(X[:, 0]) - 0.5 * np.nan_to_num(X[:, 1]) + np.sin(np.nan_to_num(X[:, 2])) + 0.2 * X[:, 3:].sum(1)
    z = np.nan_to_num(z) + 0.3 * rng.standard_normal(rows)
    if kind == "binary":
        y = (z > 0).astype(np.float32)
    elif kind == "multiclass":
        y = np.digitize(z, [-1.5, -0.5, 0.5, 1.5]).astype(np.float32)
    else:
        y = (z + rng.standard_exponential(rows)).astype(np.float32)
    return X, y


def _params(objective, quant_mode, shape, **extra):
    params = {
        "boosting": "rf",
        "device_type": "cuda",
        "objective": objective,
        "quant_mode": quant_mode,
        "bagging_fraction": 0.632,
        "bagging_freq": 1,
        "min_data_in_leaf": 5,
        "max_bin": 63,
        "metric": "None",
        "seed": 7,
        "verbose": -1,
        # selective grow-then-prune (budget-limited) or the depth-limited level prefix
        **({"num_leaves": 127} if shape == "selective" else {"num_leaves": 63, "max_depth": 6}),
    }
    if objective == "multiclass":
        params["num_class"] = 5
    params.update(extra)
    return params


def _train(params, plan, X, y, rounds, valid=None, eval_train=False, early_stopping=None, callbacks=()):
    if params["quant_mode"] == "none":
        # the arms are compared bit for bit: the one-sync host loop with the deterministic histograms (opt-in since 1.2)
        plan += ",device_tree:off,nonquant_deterministic:on"
    ds = flc.Dataset(X, label=y, params={"max_bin": 63, "verbose": -1}, free_raw_data=False)
    valid_sets, valid_names = [], []
    if eval_train:
        valid_sets.append(ds)
        valid_names.append("train")
    if valid is not None:
        valid_sets.append(flc.Dataset(valid[0], label=valid[1], reference=ds))
        valid_names.append("valid")
    evals = {}
    cbs = list(callbacks)
    if valid_sets:
        cbs.append(flc.record_evaluation(evals))
    if early_stopping is not None:
        cbs.append(flc.early_stopping(early_stopping, verbose=False))
    booster = flc.train(
        {**params, "cuda_plan": plan},
        ds,
        num_boost_round=rounds,
        valid_sets=valid_sets or None,
        valid_names=valid_names or None,
        callbacks=cbs,
        keep_training_booster=True,
    )
    return booster, evals


def _assert_same(got, want, X, name):
    (b, evals), (ref, ref_evals) = got, want
    assert _md5(b) == _md5(ref), name
    np.testing.assert_array_equal(b.predict(X[:3000]), ref.predict(X[:3000]), err_msg=name)
    assert b.current_iteration() == ref.current_iteration(), name
    np.testing.assert_array_equal(
        np.array(b._Booster__inner_predict(data_idx=0)), np.array(ref._Booster__inner_predict(data_idx=0)), err_msg=name
    )
    # the CUDA metrics reduce with atomics: the same scores give the same metric to the last bits or so
    assert evals.keys() == ref_evals.keys(), name
    for data_name, metrics in ref_evals.items():
        for metric, values in metrics.items():
            np.testing.assert_allclose(evals[data_name][metric], values, rtol=1e-12, err_msg=f"{name} {data_name}")


@pytest.mark.parametrize(
    ("objective", "kind", "quant_mode", "shape", "extra"),
    [
        ("multiclass", "multiclass", "stochastic", "selective", {"feature_fraction_bynode": 0.4}),
        ("multiclass", "multiclass", "stochastic", "prefix", {"feature_fraction": 0.6}),
        # error feedback: one round per group (the class trees of a round), the residual slot per class
        ("multiclass", "multiclass", "fixedpoint", "selective", {}),
        ("multiclass", "multiclass", "none", "selective", {"feature_fraction_bynode": 0.4}),
        ("binary", "binary", "stochastic", "selective", {"feature_fraction": 0.6, "feature_fraction_bynode": 0.5}),
        ("binary", "binary", "fixedpoint", "prefix", {"feature_fraction_bynode": 0.4}),
        ("binary", "binary", "none", "prefix", {}),
        ("regression", "reg", "stochastic", "prefix", {"feature_fraction_bynode": 0.4}),
        (
            "regression",
            "reg",
            "stochastic",
            "selective",
            {"bagging_fraction": 1.0, "bagging_freq": 0, "feature_fraction": 0.5},
        ),
        # leaf renewal: the tree's own slot's partition renews it
        ("regression_l1", "reg", "stochastic", "selective", {}),
        ("quantile", "reg", "fixedpoint", "prefix", {"alpha": 0.7}),
    ],
)
def test_forest_batched_same_forest_cuda(objective, kind, quant_mode, shape, extra):
    X, y = _data(kind)
    params = _params(objective, quant_mode, shape, **extra)
    want = _train(params, OFF, X, y, 13)
    for name, plan in GROUPS.items():
        _assert_same(_train(params, plan, X, y, 13), want, X, name)


@pytest.mark.parametrize("objective", ["multiclass", "multiclassova"])
@pytest.mark.parametrize("empty", [True, False])
def test_forest_batched_empty_class_cuda(objective, empty):
    """Forest plans preserve valid class scores when a fixedpoint class has no rows."""
    X, y = _data("multiclass", rows=6000)
    if empty:
        y[y == 2] = 1
    Xv, yv = _data("multiclass", rows=1200, seed=11)
    if empty:
        yv[yv == 2] = 1
    params = _params(objective, "fixedpoint", "prefix", metric="multi_logloss")
    if objective == "multiclassova":
        params["num_class"] = 5
    want, want_evals = _train(params, OFF, X, y, 4, valid=(Xv, yv), eval_train=True)
    got, got_evals = _train(params, GROUPS["auto"], X, y, 4, valid=(Xv, yv), eval_train=True)
    assert _md5(got) == _md5(want)
    assert got.current_iteration() == want.current_iteration() == 4
    assert got.num_trees() == want.num_trees() == 20
    np.testing.assert_array_equal(got.predict(X[:512]), want.predict(X[:512]))
    np.testing.assert_array_equal(
        np.asarray(got._Booster__inner_predict(data_idx=0)), np.asarray(want._Booster__inner_predict(data_idx=0))
    )
    assert got_evals.keys() == want_evals.keys()
    for data_name, metrics in want_evals.items():
        for metric, values in metrics.items():
            np.testing.assert_allclose(got_evals[data_name][metric], values, rtol=1e-12)

    blocks = _strip_parameters(got.model_to_string()).split("end of trees")[0].split("\nTree=")[1:]
    leaf_counts = [
        int(next(line.split("=")[1] for line in block.splitlines() if line.startswith("num_leaves=")))
        for block in blocks
    ]
    assert len(leaf_counts) == 20
    if empty:
        assert all(leaf_counts[round_idx * 5 + 2] == 1 for round_idx in range(4))
        assert all(any(leaf_counts[round_idx * 5 + cls] > 1 for round_idx in range(4)) for cls in (0, 1, 3, 4))
        pred = got.predict(X[:512])
        assert np.isfinite(pred).all()
        if objective == "multiclass":
            np.testing.assert_array_equal(pred[:, 2], 0.0)
            np.testing.assert_allclose(pred.sum(axis=1), 1.0, rtol=0.0, atol=1e-7)
        else:
            assert np.all(pred[:, 2] > 0.0)
            assert np.all(pred[:, 2] < 1e-12)
            compact = _params("multiclassova", "fixedpoint", "prefix", metric="multi_logloss", num_class=4)
            kept = [0, 1, 3, 4]
            compact_y = np.searchsorted(kept, y).astype(np.float32)
            compact_model, _ = _train(compact, GROUPS["auto"], X, compact_y, 4)
            compact_pred = compact_model.predict(X[:512])
            np.testing.assert_array_equal(pred[:, kept], compact_pred)
        assert _multiclass_forest_diag(params, GROUPS["auto"], empty)
        assert not _multiclass_forest_diag(params, OFF, empty)


def test_forest_batched_readers_cuda():
    # validation and training metrics every round (the per-tree train score update with the tree's own slot and bag),
    # early stopping (the rounds grown ahead are dropped)
    X, y = _data("multiclass")
    Xv, yv = _data("multiclass", rows=7001, seed=11)
    params = _params("multiclass", "stochastic", "selective", metric="multi_logloss", feature_fraction=0.7)
    want = _train(params, OFF, X, y, 12, valid=(Xv, yv), eval_train=True)
    for name, plan in GROUPS.items():
        _assert_same(_train(params, plan, X, y, 12, valid=(Xv, yv), eval_train=True), want, X, name)
    want = _train(params, OFF, X, y, 60, valid=(Xv, yv), early_stopping=3)
    assert want[0].current_iteration() < 60  # the case stops early
    for name, plan in GROUPS.items():
        _assert_same(_train(params, plan, X, y, 60, valid=(Xv, yv), early_stopping=3), want, X, name)


@pytest.mark.parametrize(
    ("objective", "kind", "quant_mode"),
    [
        ("binary", "binary", "stochastic"),
        # error feedback: the class residuals live in the slots, which a rollback keeps
        ("multiclass", "multiclass", "fixedpoint"),
    ],
)
def test_forest_batched_reset_and_rollback_cuda(objective, kind, quant_mode):
    # a parameter reset mid-training (the rounds grown ahead were grown under the old parameters: dropped, and the
    # booster learner's tree counters and feature sampler go back to the first dropped tree's), then rollbacks
    X, y = _data(kind)
    params = _params(objective, quant_mode, "selective", feature_fraction=0.6, feature_fraction_bynode=0.5)
    reset = flc.reset_parameter(min_data_in_leaf=[5] * 4 + [40] * 8)
    results = {}
    for name, plan in {"off": OFF, **GROUPS}.items():
        booster, _ = _train(params, plan, X, y, 12, callbacks=[reset])
        booster.rollback_one_iter()
        booster.rollback_one_iter()
        for _ in range(3):
            booster.update()
        results[name] = (
            _md5(booster),
            booster.predict(X[:3000]),
            np.array(booster._Booster__inner_predict(data_idx=0)),
        )
    for name, (model, pred, train) in results.items():
        assert model == results["off"][0], name
        np.testing.assert_array_equal(pred, results["off"][1], err_msg=name)
        np.testing.assert_array_equal(train, results["off"][2], err_msg=name)


@pytest.mark.parametrize(
    ("objective", "kind", "quant_mode"),
    [
        ("binary", "binary", "stochastic"),
        ("multiclass", "multiclass", "fixedpoint"),
    ],
)
def test_forest_batched_reset_num_leaves_cuda(objective, kind, quant_mode):
    # every slot takes the new leaf budget, comparing it with the config it held (a sanitizer build checks that
    # this config is still alive)
    X, y = _data(kind)
    params = _params(objective, quant_mode, "selective")
    reset = flc.reset_parameter(num_leaves=[15] * 4 + [31] * 4 + [7] * 4)
    want = _train(params, OFF, X, y, 12, callbacks=[reset])
    got = _train(params, "auto,forest_group:4", X, y, 12, callbacks=[reset])
    _assert_same(got, want, X, "forest_group:4")


@pytest.mark.parametrize(
    ("objective", "kind", "quant_mode", "extra", "failures"),
    [
        ("multiclass", "multiclass", "fixedpoint", {}, ("slot",)),
        # the learners ahead of the failing slot have already redone their residuals and samplers
        ("multiclass", "multiclass", "fixedpoint", {"quant_bins": 128}, ("slot",)),
        ("multiclass", "multiclass", "fixedpoint", {"feature_fraction_seed": 11}, ("slot",)),
        ("binary", "binary", "stochastic", {}, ("slot",)),
        # the booster's learner cannot take the kept config back: it and the sampler may keep reading the rejected one
        ("multiclass", "multiclass", "fixedpoint", {}, ("slot", "way_back")),
    ],
)
def test_forest_batched_failed_reset_cuda(monkeypatch, objective, kind, quant_mode, extra, failures):
    # a parameter reset that fails in a booster with growth slots: it raises, the model stays, no further tree is trained
    X, y = _data(kind)
    params = _params(objective, quant_mode, "selective", feature_fraction=0.6)
    # updated by hand, so that the slots are there at the reset (train() gives them back after its last round)
    ds = flc.Dataset(X, label=y, params={"max_bin": 63, "verbose": -1}, free_raw_data=False)
    booster = flc.Booster({**params, "cuda_plan": "auto,forest_group:4"}, ds)
    for _ in range(6):
        booster.update()

    def state():
        return booster.current_iteration(), booster.model_to_string(), booster.predict(X[:3000]).tobytes()

    before = state()
    monkeypatch.setenv("FALCATA_TEST_FOREST_RESET_THROW", "63")
    if "way_back" in failures:
        monkeypatch.setenv("FALCATA_TEST_LEARNER_RESET_THROW", str(params["num_leaves"]))
    # the error is the last one thrown: the way back's, when that fails too
    error = "learner reset failure" if "way_back" in failures else "forest slot reset failure"
    with pytest.raises(flc.basic.FalcataError, match=error):
        booster.reset_parameter({"num_leaves": 63, **extra})
    monkeypatch.delenv("FALCATA_TEST_FOREST_RESET_THROW")
    monkeypatch.delenv("FALCATA_TEST_LEARNER_RESET_THROW", raising=False)
    assert state() == before
    # nothing trains or changes the model any more
    leaves = np.ascontiguousarray(booster.predict(X, pred_leaf=True), dtype=np.int32).reshape(len(X), -1)

    def refit_in_place():
        flc.basic._safe_call(
            flc.basic._LIB.FLC_BoosterRefit(
                booster._handle,
                leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int32(leaves.shape[0]),
                ctypes.c_int32(leaves.shape[1]),
            )
        )

    for change in (
        booster.update,
        refit_in_place,
        booster.rollback_one_iter,
        lambda: booster.rollback_to_iteration(3),
        booster.shuffle_models,
        lambda: booster.set_leaf_output(0, 0, 1.0),
        lambda: booster.reset_parameter({"num_leaves": 31}),
    ):
        with pytest.raises(flc.basic.FalcataError, match="create a new Booster"):
            change()
    assert state() == before


@pytest.mark.parametrize("extra", [{"bagging_freq": 2}, {"cegb_tradeoff": 0.5}])
def test_forest_batched_reset_leaving_groups_cuda(monkeypatch, extra):
    # a reset that the growth slots have no use for drops them without resizing them first: a slot that could not take
    # it (injected) does not fail the reset
    X, y = _data("binary")
    params = _params("binary", "stochastic", "selective")
    reset = {"num_leaves": 63, **extra}

    def run(plan):
        ds = flc.Dataset(X, label=y, params={"max_bin": 63, "verbose": -1}, free_raw_data=False)
        booster = flc.Booster({**params, "cuda_plan": plan}, ds)
        for _ in range(6):
            booster.update()
        booster.reset_parameter(reset)
        for _ in range(6):
            booster.update()
        return booster, {}

    want = run(OFF)
    monkeypatch.setenv("FALCATA_TEST_FOREST_RESET_THROW", "63")
    _assert_same(run("auto,forest_group:4"), want, X, str(extra))


_CHILD = r"""
import json, sys
import numpy as np
import falcata as flc
cfg = json.loads(sys.argv[1])
rng = np.random.default_rng(7)
X = rng.standard_normal((20000, 12)).astype(np.float32)
y = (X[:, 0] + 0.3 * rng.standard_normal(20000) > 0).astype(np.float32)
ds = flc.Dataset(X, label=y, params={"max_bin": 63, "verbose": -1})
flc.train(cfg, ds, num_boost_round=12)
"""


def _diag(params):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["FALCATA_DEBUG"] = "diag"
    res = subprocess.run(
        [sys.executable, "-c", _CHILD, json.dumps(params)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    return [line for line in res.stderr.splitlines() if line.startswith("[forest-diag] rounds")]


def _multiclass_forest_diag(params, plan, empty):
    child = r"""
import json, sys
import numpy as np
import falcata as flc
import falcata.libpath as libpath
cfg=json.loads(sys.argv[1]); rng=np.random.default_rng(3)
X=rng.standard_normal((3000,16)).astype(np.float32)
z=X[:,0]-0.5*X[:,1]+np.sin(X[:,2])+0.2*X[:,3:].sum(1)+0.3*rng.standard_normal(3000)
y=np.digitize(z,[-1.5,-0.5,0.5,1.5]).astype(np.float32)
if cfg['empty']: y[y==2]=1
print('FALCATA_LIB_PATH='+str(libpath._LIB_PATH))
flc.train({**cfg['params'],'cuda_plan':cfg['plan']},flc.Dataset(X,label=y),num_boost_round=2)
"""
    env = os.environ.copy()
    env["FALCATA_DEBUG"] = "diag"
    cfg = {"params": params, "plan": plan, "empty": empty}
    res = subprocess.run(
        [sys.executable, "-c", child, json.dumps(cfg)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    child_lib = next(
        line.removeprefix("FALCATA_LIB_PATH=")
        for line in res.stdout.splitlines()
        if line.startswith("FALCATA_LIB_PATH=")
    )
    assert os.path.realpath(child_lib) == os.path.realpath(flc_libpath._LIB_PATH)
    return [line for line in res.stderr.splitlines() if line.startswith("[forest-diag] rounds")]


@pytest.mark.parametrize(
    ("extra", "engaged"),
    [
        ({}, True),
        ({"cuda_plan": "auto,forest_group:4"}, True),
        ({"cuda_plan": "auto,forest_batched:off"}, False),
        # the sampler carries a round's bag into the next ones / the host sampler's stream
        ({"bagging_freq": 2}, False),
        ({"pos_bagging_fraction": 0.8}, False),
        ({"data_sample_strategy": "goss", "bagging_freq": 0, "bagging_fraction": 1.0}, False),
        # per-node draws from the shared stream
        ({"feature_fraction_bynode": 0.5, "interaction_constraints": [[0, 1, 2], [3, 4, 5]]}, False),
        ({"linear_tree": True}, False),
    ],
)
def test_forest_batched_engages_cuda(extra, engaged):
    params = {
        "boosting": "rf",
        "device_type": "cuda",
        "objective": "binary",
        "quant_mode": "stochastic",
        "bagging_fraction": 0.632,
        "bagging_freq": 1,
        "num_leaves": 31,
        "verbose": -1,
        **extra,
    }
    lines = _diag(params)
    assert bool(lines) == engaged, lines
    if "forest_group:4" in params.get("cuda_plan", ""):
        # 12 rounds in groups of 4 (one tree per round)
        assert len(lines) == 3, lines
        assert all(" 4 trees on 4 slots" in line for line in lines), lines


_LOG_CHILD = r"""
import json, sys
import numpy as np
import falcata as flc
cfg = json.loads(sys.argv[1])

class Logger:
    def __init__(self):
        self.lines = []
    def info(self, msg):
        self.lines.append(msg)
    def warning(self, msg):
        self.lines.append(msg)

logger = Logger()
if cfg["logger"]:
    flc.register_logger(logger)
rng = np.random.default_rng(7)
X = rng.standard_normal((3000, 8)).astype(np.float32)
y = np.digitize(X[:, 0] + 0.3 * rng.standard_normal(3000), [-1.0, 0.0, 1.0]).astype(np.float32)
ds = flc.Dataset(X, label=y, params={"max_bin": 63, "verbose": -1})
flc.train(cfg["params"], ds, num_boost_round=8)
print("LOGGER_LINES " + json.dumps(logger.lines), file=sys.stderr)
"""


def _log_run(params, logger):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    res = subprocess.run(
        [sys.executable, "-c", _LOG_CHILD, json.dumps({"params": params, "logger": logger})],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    lines = next(line for line in res.stderr.splitlines() if line.startswith("LOGGER_LINES "))
    return res.stdout, json.loads(lines[len("LOGGER_LINES ") :])


@pytest.mark.parametrize("plan", [OFF, "auto", "auto,forest_group:12"])
def test_forest_batched_slot_threads_log_like_the_caller_cuda(plan):
    # the log level and callback are per thread: the slot threads take the caller's. Trees that stop early (more
    # leaves than the bagged data supports) warn "No further splits with positive gain" once per tree
    params = {
        "boosting": "rf",
        "device_type": "cuda",
        "objective": "multiclass",
        "num_class": 4,
        "quant_mode": "stochastic",
        "bagging_fraction": 0.632,
        "bagging_freq": 1,
        "num_leaves": 2000,
        "min_data_in_leaf": 20,
        "seed": 7,
        "cuda_plan": plan,
    }
    # verbose=-1: nothing on stdout, nothing to a logger
    stdout, logged = _log_run({**params, "verbose": -1}, logger=True)
    assert "No further splits" not in stdout, stdout[-2000:]
    assert not any("No further splits" in line for line in logged), logged[:5]
    # verbose=0: every warning goes to the registered logger, none to stdout, as many as without the key
    stdout, logged = _log_run({**params, "verbose": 0}, logger=True)
    _, logged_off = _log_run({**params, "verbose": 0, "cuda_plan": OFF}, logger=True)
    assert "No further splits" not in stdout, stdout[-2000:]
    warned = sorted(line for line in logged if "No further splits" in line)
    assert warned, logged[:5]
    assert warned == sorted(line for line in logged_off if "No further splits" in line)


_UPDATE_CHILD = r"""
import json, sys
import numpy as np
import falcata as flc
cfg = json.loads(sys.argv[1])
rng = np.random.default_rng(7)
X = rng.standard_normal((20000, 12)).astype(np.float32)
y = np.digitize(X[:, 0] + 0.3 * rng.standard_normal(20000), [-1.0, -0.3, 0.3, 1.0]).astype(np.float32)
booster = flc.Booster(params=cfg["params"], train_set=flc.Dataset(X, label=y, params={"max_bin": 63, "verbose": -1}))
for _ in range(cfg["rounds"]):
    booster.update()
print(booster.current_iteration())
"""


def test_forest_batched_update_past_num_iterations_keeps_slots_cuda():
    # an update() loop that runs past num_iterations (the Booster default is 100) makes the class slots once more after
    # the planned rounds and keeps them; it used to make and free every class's slot each round (#768). The forest is
    # the sequential learner's either way
    params = {
        "boosting": "rf",
        "device_type": "cuda",
        "objective": "multiclass",
        "num_class": 5,
        "quant_mode": "stochastic",
        "bagging_fraction": 0.632,
        "bagging_freq": 1,
        "num_leaves": 31,
        "num_iterations": 3,
        "seed": 7,
        "verbose": -1,
    }
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["FALCATA_DEBUG"] = "diag"
    res = subprocess.run(
        [sys.executable, "-c", _UPDATE_CHILD, json.dumps({"params": params, "rounds": 15})],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    assert res.stdout.split()[-1] == "15"
    inits = [line for line in res.stderr.splitlines() if line.startswith("[forest-diag] slot ")]
    # slot 0 is the booster's learner; the other classes' slots are made for the planned rounds and once more after
    # (at least once: the forest trainer engaged)
    assert params["num_class"] - 1 <= len(inits) <= 2 * (params["num_class"] - 1), inits

    X, y = _data("multiclass")
    models = {}
    for name, plan in {"off": OFF, "auto": "auto"}.items():
        q = {**params, "num_iterations": 4, "cuda_plan": plan, "min_data_in_leaf": 5, "max_bin": 63}
        booster = flc.Booster(params=q, train_set=flc.Dataset(X, label=y, params={"max_bin": 63, "verbose": -1}))
        for _ in range(11):
            booster.update()
        models[name] = (_md5(booster), booster.predict(X[:3000]))
    assert models["auto"][0] == models["off"][0]
    np.testing.assert_array_equal(models["auto"][1], models["off"][1])


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"feature_fraction": 0.5},
        {"feature_fraction_bynode": 0.5},
        {"extra_trees": True},
        {"feature_fraction": 0.5, "feature_fraction_bylevel": 0.5},
        {"feature_fraction": 0.5, "feature_fraction_bynode": 0.5, "extra_trees": True},
        {"tree_growth": "oblivious", "max_depth": 3, "feature_fraction": 0.5},
        {"honest": True, "feature_fraction": 0.5},
    ],
)
@pytest.mark.parametrize(
    ("quant_extra", "plan_off", "plan_on"),
    [
        # Original #1397 repro (deterministic=True)
        ({"deterministic": True}, "auto,forest_batched:off", "auto,forest_batched:on"),
        # Multi-job forest groups (rounds > 1 with interleaved empty and non-empty bags)
        ({"quant_mode": "stochastic"}, "auto,forest_batched:off", "auto,forest_group:4"),
        ({"quant_mode": "stochastic"}, "auto,forest_batched:off", "auto,forest_group:8"),
        (
            {"quant_mode": "fixedpoint", "deterministic": True},
            "auto,quant_ef:off,device_tree:off,forest_batched:off",
            "auto,quant_ef:off,device_tree:off,forest_group:4",
        ),
    ],
)
def test_forest_batched_empty_bag_exact_parity_cuda(extra, quant_extra, plan_off, plan_on):
    """Issue #1397: batched CUDA RF must match one-tree-at-a-time exactly even when bags are empty."""
    rng = np.random.default_rng(0)
    n = 12
    X = rng.normal(size=(n, 8)).astype("f4")
    y = X[:, 0] + 0.2 * rng.normal(size=n)

    def _run(plan):
        params = {
            "objective": "regression",
            "boosting": "rf",
            "bagging_freq": 1,
            "bagging_fraction": 0.12,
            "min_data_in_leaf": 1,
            "min_data_in_bin": 1,
            "min_sum_hessian_in_leaf": 0,
            "num_leaves": 8,
            "verbose": -1,
            "device_type": "cuda",
            "seed": 3,
            "cuda_plan": plan,
            **quant_extra,
            **extra,
        }
        return flc.train(params, flc.Dataset(X, y), 60)

    b_off = _run(plan_off)
    b_on = _run(plan_on)
    one_leaf = sum(t["num_leaves"] <= 1 for t in b_off.dump_model()["tree_info"])
    assert one_leaf >= 10, "Expected empty-bag one-leaf trees to exercise the bug path"
    assert _md5(b_on) == _md5(b_off)
    np.testing.assert_array_equal(b_on.predict(X), b_off.predict(X))


def test_forest_batched_empty_bag_multiclass_and_rollback_cuda():
    """Multi-job multiclass groups and rollback with empty bags match sequential RF bit-for-bit."""
    rng = np.random.default_rng(0)
    n = 12
    X = rng.normal(size=(n, 8)).astype("f4")
    y = (np.arange(n) % 3).astype("f4")

    base = {
        "objective": "multiclass",
        "num_class": 3,
        "boosting": "rf",
        "bagging_freq": 1,
        "bagging_fraction": 0.12,
        "min_data_in_leaf": 1,
        "min_data_in_bin": 1,
        "min_sum_hessian_in_leaf": 0,
        "num_leaves": 8,
        "feature_fraction": 0.5,
        "feature_fraction_bynode": 0.5,
        "quant_mode": "stochastic",
        "verbose": -1,
        "device_type": "cuda",
        "seed": 3,
    }
    b_off = flc.train({**base, "cuda_plan": "auto,forest_batched:off"}, flc.Dataset(X, y), 40)
    b_on = flc.train({**base, "cuda_plan": "auto,forest_group:6"}, flc.Dataset(X, y), 40)
    assert _md5(b_on) == _md5(b_off)
    np.testing.assert_array_equal(b_on.predict(X), b_off.predict(X))

    # Rollback across a multi-job group containing empty bags restores exact pre-round state.
    b_rb_off = flc.Booster(
        {**base, "num_iterations": 25, "cuda_plan": "auto,forest_batched:off"},
        flc.Dataset(X, y),
    )
    b_rb_on = flc.Booster(
        {**base, "num_iterations": 25, "cuda_plan": "auto,forest_group:6"},
        flc.Dataset(X, y),
    )
    for _ in range(15):
        b_rb_off.update()
        b_rb_on.update()
    b_rb_off.rollback_one_iter()
    b_rb_on.rollback_one_iter()
    for _ in range(5):
        b_rb_off.update()
        b_rb_on.update()
    assert _md5(b_rb_on) == _md5(b_rb_off)
    np.testing.assert_array_equal(b_rb_on.predict(X), b_rb_off.predict(X))
