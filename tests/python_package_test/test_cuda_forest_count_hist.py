# coding: utf-8
"""A random forest's histograms from counts (cuda_plan key forest_count_hist).

A forest's gradients are constant for the whole training (computed once from the init score) and, per class tree,
take few values with one hessian value. Where the non-quantized learner would run the deterministic fp64 construct,
forest_count_hist (default on) runs a count construct: one byte per row codes the row's gradient value, integer
atomics count per bin the rows and their code sum, and a convert kernel stores the fp64 (gradient, hessian) pair. A
check when the codes are built (constant hessian, at most 256 values, the exactness bound of
docs/design/forest-count-histograms.md) makes the stored pair the exact sum the deterministic construct's fixed-order
double merge produces, so the histograms, the splits and the model are the same: md5-identical to the key-off model
wherever the key-off learner runs the deterministic construct. Where it runs the float atomic construct instead (the
compact column view of feature_fraction < 1; levels with more pairs than the deterministic slot slab holds,
test_count_hist_level_beyond_det_pairs) its sums round and its model need not be run-to-run stable; the count construct's are exact
and deterministic, and its predictions agree with the key-off ones to rounding. Every model comparison here asks
for the deterministic non-quantized histograms (cuda_plan key nonquant_deterministic, opt-in since 1.2; _det), so
"key off" means forest_count_hist off on the deterministic constructs, as when this was written; the engagement
checks run the default plan.
"""

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)

OFF = "auto,forest_count_hist:off,device_tree:off"
ON = "auto,device_tree:off"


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
    X[:, :4] = np.round(X[:, :4] * 2)  # few-bin columns
    X[rng.random(X.shape) < 0.03] = np.nan
    z = np.nan_to_num(X[:, 0]) - 0.5 * np.nan_to_num(X[:, 1]) + np.sin(np.nan_to_num(X[:, 5])) + 0.2 * X[:, 6:].sum(1)
    z = np.nan_to_num(z) + 0.3 * rng.standard_normal(rows)
    if kind == "binary":
        y = (z > 0).astype(np.float32)
    elif kind == "imbalanced":
        y = (z > 2.2).astype(np.float32)
    elif kind == "multiclass":
        y = np.digitize(z, [-1.5, -0.5, 0.5, 1.5]).astype(np.float32)
    elif kind == "lattice":
        # five label values (Numerai-like targets 0, 0.25, ..., 1)
        y = (np.digitize(z, [-1.0, -0.3, 0.3, 1.0]) * 0.25).astype(np.float32)
    else:
        y = (z + rng.standard_exponential(rows)).astype(np.float32)
    return X, y


def _params(objective, shape, **extra):
    params = {
        "boosting": "rf",
        "device_type": "cuda",
        "objective": objective,
        "quant_mode": "none",
        "bagging_fraction": 0.632,
        "bagging_freq": 1,
        "min_data_in_leaf": 1,
        "feature_fraction_bynode": 0.25,
        "max_bin": 63,
        "metric": "None",
        "seed": 7,
        "verbose": -1,
        # selective grow-then-prune (budget-limited), the depth-limited level prefix, or a standard shape
        **{
            "selective": {"num_leaves": 255},
            "depth": {"num_leaves": 4095, "max_depth": 8},
            "std": {"num_leaves": 31, "min_data_in_leaf": 20},
        }[shape],
    }
    if objective in ("multiclass", "multiclassova"):
        params["num_class"] = 5
    params.update(extra)
    return params


def _det(params, plan):
    """plan with the deterministic non-quantized histograms (opt-in since 1.2) for a non-quantized forest"""
    return plan + ",nonquant_deterministic:on" if params.get("quant_mode") == "none" else plan


def _train(params, plan, X, y, rounds, weight=None):
    ds = flc.Dataset(X, label=y, weight=weight, params={"max_bin": 63, "verbose": -1}, free_raw_data=False)
    return flc.train({**params, "cuda_plan": _det(params, plan)}, ds, num_boost_round=rounds)


QUALIFYING = [
    ("binary", "binary"),
    ("binary", "imbalanced"),
    ("multiclass", "multiclass"),
    ("multiclassova", "multiclass"),
    ("regression", "lattice"),
    ("regression", "binary"),
]


@pytest.mark.parametrize(("objective", "kind"), QUALIFYING)
@pytest.mark.parametrize("shape", ["selective", "depth", "std"])
def test_count_hist_same_model(objective, kind, shape):
    # every qualifying objective: the key-on model is the key-off model (same histogram bits), run to run
    X, y = _data(kind)
    params = _params(objective, shape)
    rounds = 6
    ref = _train(params, OFF, X, y, rounds)
    got = _train(params, ON, X, y, rounds)
    again = _train(params, ON, X, y, rounds)
    name = f"{objective}/{kind}/{shape}"
    assert _md5(got) == _md5(ref), name
    assert _md5(again) == _md5(got), name
    np.testing.assert_array_equal(got.predict(X[:3000]), ref.predict(X[:3000]), err_msg=name)


@pytest.mark.parametrize(
    "extra",
    [
        {"feature_fraction_bynode": 1.0},  # no per-node sampling
        {"cuda_plan_extra": "forest_batched:off"},  # one tree after another (stage-1 learner)
        {"cuda_plan_extra": "forest_group:3"},
        {"max_bin": 255},
    ],
    ids=["bynode1", "sequential", "group3", "bin255"],
)
def test_count_hist_same_model_variants(extra):
    X, y = _data("multiclass")
    extra = dict(extra)
    plan_extra = extra.pop("cuda_plan_extra", "")
    params = _params("multiclass", "selective", **extra)
    plan_off = OFF + ("," + plan_extra if plan_extra else "")
    plan_on = ON + ("," + plan_extra if plan_extra else "")
    ref = _train(params, plan_off, X, y, 4)
    got = _train(params, plan_on, X, y, 4)
    assert _md5(got) == _md5(ref), extra
    np.testing.assert_array_equal(got.predict(X[:3000]), ref.predict(X[:3000]))


@pytest.mark.parametrize(
    ("objective", "extra"),
    [
        ("binary", {}),
        ("multiclass", {}),
        # no row sampling (rf then needs feature_fraction < 1)
        ("binary", {"bagging_fraction": 1.0, "bagging_freq": 0, "feature_fraction": 0.8}),
    ],
    ids=["binary", "multiclass", "nobag"],
)
def test_count_hist_compact_view_deterministic(objective, extra):
    # feature_fraction < 1 puts the tree on the compact column view, whose key-off batched construct is the float
    # atomic kernel (not run-to-run stable); the count construct serves it with exact integer sums: the key-on model
    # is run-to-run identical, and its predictions are the key-off ones to rounding (most rows), up to the occasional
    # split the key-off rounding moves
    X, y = _data("binary" if objective == "binary" else "multiclass")
    params = _params(objective, "selective", **{"feature_fraction": 0.5, "feature_fraction_bynode": 1.0, **extra})
    got = _train(params, ON, X, y, 6)
    again = _train(params, ON, X, y, 6)
    ref = _train(params, OFF, X, y, 6)
    assert _md5(again) == _md5(got)
    np.testing.assert_array_equal(again.predict(X[:3000]), got.predict(X[:3000]))
    diff = np.abs(got.predict(X[:3000]) - ref.predict(X[:3000]))
    assert float(np.median(diff)) < 1e-5, float(np.median(diff))
    assert float(np.mean(diff)) < 1e-2, float(np.mean(diff))


_CHILD = """
import json, sys
import numpy as np
import falcata as flc
cfg = json.loads(sys.argv[1])
kind = cfg.pop("_labels")
# label kinds with exact counts: 256 / 257 values in equal numbers (the regression gradients are then 256 / 257
# half-integers or integers), and 0 / 0.5 / 1 whose mean is 0.5 + 2.5e-5 (one gradient value ~2.5e-5: the exactness
# bound fails at 20000 rows)
rows = {"values256": 256 * 78, "values257": 257 * 77}.get(kind, 20000)
rng = np.random.default_rng(7)
X = rng.standard_normal((rows, 12)).astype(np.float32)
X[:, :3] = np.round(X[:, :3])
z = X[:, 0] + 0.3 * rng.standard_normal(rows)
if kind == "binary":
    y = (z > 0).astype(np.float32)
elif kind == "lattice":
    y = (np.digitize(z, [-1.0, 0.0, 1.0]) * 0.25).astype(np.float32)
elif kind == "tenths5":
    y = (np.digitize(z, [-1.0, -0.3, 0.3, 1.0]) * 0.1).astype(np.float32)
elif kind == "tenths7":
    y = (np.digitize(z, [-1.5, -1.0, -0.3, 0.3, 1.0, 1.5]) * 0.1).astype(np.float32)
elif kind == "multiclass":
    y = np.digitize(z, [-1.0, 0.0, 1.0]).astype(np.float32)
elif kind in ("values256", "values257"):
    y = rng.permutation(np.arange(rows) % int(kind[-3:])).astype(np.float32)
elif kind == "boundfail":
    y = rng.permutation(np.concatenate([np.zeros(6999), np.full(6001, 0.5), np.ones(7000)])).astype(np.float32)
else:
    y = z.astype(np.float32)
w = rng.uniform(0.5, 2.0, rows).astype(np.float32) if cfg.pop("_weights", False) else None
ds = flc.Dataset(X, label=y, weight=w, params={"max_bin": 63, "verbose": -1})
flc.train(cfg, ds, num_boost_round=4)
"""


def _diag(params, labels="binary", weights=False):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["FALCATA_DEBUG"] = "diag"
    cfg = {**params, "_labels": labels, "_weights": weights}
    res = subprocess.run(
        [sys.executable, "-c", _CHILD, json.dumps(cfg)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    return [line for line in res.stderr.splitlines() if line.startswith("[count-hist-diag]")]


def _small(objective, **extra):
    params = {
        "boosting": "rf",
        "device_type": "cuda",
        "objective": objective,
        "num_leaves": 63,
        "bagging_fraction": 0.632,
        "bagging_freq": 1,
        "feature_fraction_bynode": 0.5,
        "quant_mode": "none",
        "metric": "None",
        "seed": 3,
        "verbose": -1,
        "cuda_plan": "auto,device_tree:off",
    }
    params.update(extra)
    return params


@pytest.mark.parametrize(
    ("params", "labels", "weights", "expected"),
    [
        (_small("binary"), "binary", False, "count construct"),
        (_small("multiclassova", num_class=4), "multiclass", False, "count construct"),
        (_small("multiclass", num_class=4), "multiclass", False, "count construct"),
        (_small("regression"), "lattice", False, "count construct"),
        # not a forest objective of the key: the deterministic construct
        (_small("huber"), "lattice", False, "deterministic construct: objective huber"),
        # weights: many gradient values, no constant hessian
        (_small("binary"), "binary", True, "deterministic construct: weights"),
        # continuous labels: thousands of gradient values
        (_small("regression"), "continuous", False, "deterministic construct: more than 256 gradient values"),
        # the 256 / 257 boundary
        (_small("regression"), "values256", False, "count construct"),
        (_small("regression"), "values257", False, "deterministic construct: more than 256 gradient values"),
        # one gradient value of ~2.5e-5 next to +-0.5: 2 max|M| n >= 2^53
        (_small("regression"), "boundfail", False, "deterministic construct: exactness bound"),
        # label weights scale the hessian per class: not constant
        (_small("binary", is_unbalance=True), "binary", False, "deterministic construct: hessian not constant"),
    ],
    ids=[
        "binary",
        "multiclassova",
        "multiclass",
        "regression",
        "huber",
        "weights",
        "continuous",
        "values256",
        "values257",
        "boundfail",
        "unbalanced",
    ],
)
def test_count_hist_engagement(params, labels, weights, expected):
    lines = _diag(params, labels=labels, weights=weights)
    assert any(line.startswith("[count-hist-diag] " + expected) for line in lines), lines


@pytest.mark.parametrize(
    "params",
    [
        _small("binary", cuda_plan="auto,device_tree:off,forest_count_hist:off"),
        _small("binary", quant_mode="stochastic"),
        _small("binary", boosting="gbdt"),
    ],
    ids=["key-off", "quantized", "gbdt"],
)
def test_count_hist_not_engaged(params):
    # key off, quantized gradients (their own integer pipeline) and gbdt never take the count construct
    assert _diag(params) == []


@pytest.mark.parametrize(
    ("objective", "labels", "weights"),
    [("huber", "lattice", False), ("binary", "binary", True), ("regression", "continuous", False)],
    ids=["huber", "weights", "continuous"],
)
def test_count_hist_non_qualifying_keeps_the_old_path(objective, labels, weights):
    # a tree that does not qualify runs the deterministic construct: the same model with the key on and off
    rng = np.random.default_rng(11)
    X, y = _data("lattice" if labels == "lattice" else ("binary" if labels == "binary" else "regression"))
    w = rng.uniform(0.5, 2.0, len(y)).astype(np.float32) if weights else None
    params = _params(objective, "selective")
    ref = _train(params, OFF, X, y, 4, weight=w)
    got = _train(params, ON, X, y, 4, weight=w)
    assert _md5(got) == _md5(ref)


@pytest.mark.parametrize(
    ("labels", "layout"),
    [("binary", "packed"), ("values256", "packed"), ("tenths5", "per-value counts"), ("tenths7", "wide")],
)
def test_count_hist_layouts(labels, layout):
    # the code layout the values call for (one 64-bit word for small code sums; per-value row counts for 3-6 values
    # whose code sums do not fit 32 bits; a 64-bit sum and a 32-bit count otherwise) ...
    lines = _diag(_small("regression"), labels=labels)
    codes = [line for line in lines if " codes for gradients " in line]
    assert codes, lines
    assert all(line.rstrip().endswith(layout) or (layout + " ") in line for line in codes), lines
    assert any(line == "[count-hist-diag] count construct" for line in lines), lines


@pytest.mark.parametrize("labels", ["tenths5", "tenths7"])
def test_count_hist_layouts_same_model(labels):
    # ... and the same model as the key off in every layout
    rng = np.random.default_rng(5)
    X = rng.standard_normal((30011, 16)).astype(np.float32)
    X[:, :4] = np.round(X[:, :4] * 2)
    z = X[:, 0] - 0.5 * X[:, 1] + 0.3 * rng.standard_normal(len(X))
    cuts = [-1.0, -0.3, 0.3, 1.0] if labels == "tenths5" else [-1.5, -1.0, -0.3, 0.3, 1.0, 1.5]
    y = (np.digitize(z, cuts) * 0.1).astype(np.float32)
    params = _params("regression", "selective")
    ref = _train(params, OFF, X, y, 5)
    got = _train(params, ON, X, y, 5)
    assert _md5(got) == _md5(ref)


def test_count_hist_default_plan():
    # the default plan (graph loop allowed: the forest slots never take it)
    X, y = _data("binary")
    params = _params("binary", "selective")
    ref = _train(params, "auto,forest_count_hist:off", X, y, 6)
    got = _train(params, "auto", X, y, 6)
    assert _md5(got) == _md5(ref)


def test_count_hist_reset_rebuilds_codes():
    # a parameter reset every round clears the codes cache (the learners' ResetConfig); every tree after it builds the
    # codes again and the model is the key-off one
    X, y = _data("multiclass")
    params = _params("multiclass", "std")
    models = []
    for plan in (OFF, ON):
        ds = flc.Dataset(
            X, label=y, params={"max_bin": 63, "verbose": -1, "feature_pre_filter": False}, free_raw_data=False
        )
        b = flc.train(
            {**params, "cuda_plan": _det(params, plan)},
            ds,
            num_boost_round=5,
            callbacks=[flc.reset_parameter(min_data_in_leaf=lambda i: 20 + (i % 2))],
        )
        models.append(_md5(b))
    assert models[0] == models[1]


def test_count_hist_level_beyond_det_pairs():
    # 300 features x 255 bins at depth 12: levels with more pairs than the deterministic slot slab holds rows of this
    # wide histogram (key off: the float atomic kernel there); the count construct serves them in chunks of the
    # scratch's rows, run to run the same, and gives the trees of the per-leaf deterministic construct (hybrid:off, key
    # off)
    rng = np.random.default_rng(9)
    X = rng.standard_normal((100000, 300)).astype(np.float32)
    z = X[:, 0] - 0.5 * X[:, 1] + np.sin(X[:, 4]) + 0.2 * X[:, 5:25].sum(1) + 0.5 * rng.standard_normal(len(X))
    y = (z > 0).astype(np.float32)
    params = _params("binary", "depth", max_depth=12, max_bin=255, feature_fraction_bynode=0.1)
    ds = flc.Dataset(X, label=y, params={"max_bin": 255, "verbose": -1, "min_data_in_leaf": 1}, free_raw_data=False)
    got = flc.train({**params, "cuda_plan": _det(params, ON)}, ds, num_boost_round=2)
    again = flc.train({**params, "cuda_plan": _det(params, ON)}, ds, num_boost_round=2)
    ref = flc.train({**params, "cuda_plan": _det(params, OFF + ",hybrid:off")}, ds, num_boost_round=2)
    assert _md5(again) == _md5(got)
    # wide levels: about 1000 pairs at depth 11 (the slot slab holds fewer rows of this 76.5k-bin histogram)
    assert max(t["num_leaves"] for t in got.dump_model()["tree_info"]) > 1500
    np.testing.assert_array_equal(got.predict(X[:5000]), ref.predict(X[:5000]))


_OOM_CHILD = """
import hashlib, json, sys
import numpy as np
import falcata as flc
rng = np.random.default_rng(3)
X = rng.standard_normal((20000, 16)).astype(np.float32)
y = (X[:, 0] + 0.3 * rng.standard_normal(20000) > 0).astype(np.float32)
params = json.loads(sys.argv[1])
ds = flc.Dataset(X, label=y, params={"max_bin": 63, "verbose": -1})
b = flc.train(params, ds, num_boost_round=24)
model = b.model_to_string()
out, skip = [], False
for line in model.splitlines():
    if line.startswith("parameters:"):
        skip = True
    if not skip:
        out.append(line)
    if line.startswith("end of parameters"):
        skip = False
print("MD5", hashlib.md5("\\n".join(out).encode()).hexdigest())
"""


def _oom_child(params, inject, hook="FALCATA_TEST_FOREST_OOM_GROUP"):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    if inject is not None:
        env[hook] = str(inject)
    res = subprocess.run(
        [sys.executable, "-c", _OOM_CHILD, json.dumps(params)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    md5 = [line.split()[1] for line in res.stdout.splitlines() if line.startswith("MD5 ")]
    return md5[0], res.stdout + res.stderr


@pytest.mark.parametrize("quant_mode", ["none", "stochastic"])
def test_forest_group_out_of_memory_retried(quant_mode):
    # a group that fails for device memory is grown again on one round's slots (the others freed), with a warning:
    # the same forest as an undisturbed run (the trees do not depend on the group size)
    params = {
        "boosting": "rf",
        "device_type": "cuda",
        "objective": "binary",
        "num_leaves": 63,
        "bagging_fraction": 0.632,
        "bagging_freq": 1,
        "feature_fraction_bynode": 0.5,
        "quant_mode": quant_mode,
        "metric": "None",
        "seed": 3,
        "verbose": 0,
        "cuda_plan": "auto,forest_group:4",
    }
    params["cuda_plan"] = _det(params, params["cuda_plan"])
    want, _ = _oom_child(params, None)
    got, log = _oom_child(params, 1)
    assert got == want
    assert "ran out of device memory" in log, log[-3000:]


@pytest.mark.parametrize("quant_mode", ["stochastic", "none"])
def test_forest_group_out_of_memory_inside_a_tree(quant_mode):
    # the failure INSIDE a tree of the booster's own learner (slot 0, which the retry keeps), after it wrote histograms
    # of its first levels; depth-limited trees that grow from tree to tree, so the aborted tree used histogram slots
    # beyond the last completed tree's: the next tree on that learner zeroes every slot first (the accumulating
    # quantized construct would add the leftovers), and the forest is the undisturbed one
    params = {
        "boosting": "rf",
        "device_type": "cuda",
        "objective": "binary",
        "num_leaves": 255,
        "max_depth": 8,
        "min_data_in_leaf": 1,
        "bagging_fraction": 0.632,
        "bagging_freq": 1,
        "feature_fraction_bynode": 0.5,
        "quant_mode": quant_mode,
        "metric": "None",
        "seed": 3,
        "verbose": 0,
        "cuda_plan": "auto,forest_group:4",
    }
    params["cuda_plan"] = _det(params, params["cuda_plan"])
    want, _ = _oom_child(params, None)
    got, log = _oom_child(params, 5, hook="FALCATA_TEST_FOREST_ABORT_TREE")
    assert "ran out of device memory" in log, log[-3000:]
    assert got == want


@pytest.mark.parametrize(
    ("objective", "extra"),
    [
        ("binary", {}),
        ("binary", {"max_depth": 6, "num_leaves": 63}),
        ("binary", {"num_leaves": 255}),
        ("binary", {"deterministic": True, "quant_mode": "none"}),
        ("binary", {"_plan_extra": ",forest_group:4"}),
        ("multiclass", {"num_class": 3}),
        ("regression", {}),
    ],
    ids=[
        "binary-default",
        "binary-depth6",
        "binary-leaves255",
        "binary-det-none",
        "binary-forest-group4",
        "multiclass",
        "regression-2val",
    ],
)
def test_count_hist_set_label_mid_training_invalidates_cache(objective, extra):
    # Regression test for #1431: updating Dataset labels mid-training during boosting=rf must invalidate
    # CUDACountHistCache so later trees do not reuse the old labels' gradient codes (including when pre-grown
    # forest_group rounds are queued and dropped).
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 6))
    z = X[:, 0] + X[:, 1] * X[:, 2]
    if objective == "multiclass":
        y = np.digitize(z, [-0.5, 0.5]).astype(float)
        new_y = (y + 1) % 3
    else:
        y = (z > 0.8).astype(float)
        new_y = 1.0 - y

    extra_params = dict(extra)
    plan_extra = extra_params.pop("_plan_extra", "")

    def _run(labels, updated_labels=None, plan="auto"):
        params = {
            "objective": objective,
            "boosting": "rf",
            "bagging_freq": 1,
            "bagging_fraction": 0.7,
            "device_type": "cuda",
            "cuda_plan": plan,
            "seed": 1,
            "verbosity": -1,
            **extra_params,
        }
        data = flc.Dataset(X, labels)
        booster = flc.Booster(params, data)
        for i in range(6):
            if i == 3 and updated_labels is not None:
                data.set_label(updated_labels)
            booster.update()
        return booster.predict(X, start_iteration=3)

    det_on = "auto,nonquant_deterministic:on" + plan_extra
    det_off = "auto,nonquant_deterministic:on,forest_count_hist:off" + plan_extra
    got = _run(y, new_y, plan=det_on)
    expected = _run(new_y, plan=det_on)
    ref_off = _run(y, new_y, plan=det_off)
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(got, ref_off)


def test_count_hist_set_label_rebuilds_codes_diag():
    # Confirm forest_count_hist actually engages before and after set_label (rebuilding codes twice).
    script = """
import numpy as np
import falcata as flc

rng = np.random.default_rng(0)
X = rng.normal(size=(3000, 6))
y = (X[:, 0] + X[:, 1] * X[:, 2] > 0.8).astype(float)
params = {
    "objective": "binary",
    "boosting": "rf",
    "bagging_freq": 1,
    "bagging_fraction": 0.7,
    "device_type": "cuda",
    "cuda_plan": "auto",
    "seed": 1,
    "verbosity": -1,
}
data = flc.Dataset(X, y)
booster = flc.Booster(params, data)
for i in range(6):
    if i == 3:
        data.set_label(1.0 - y)
    booster.update()
preds = booster.predict(X, start_iteration=3)
acc = float(np.mean((preds > 0.5) == (1.0 - y)))
assert acc > 0.90, f"expected accuracy > 0.90 on default plan after set_label, got {acc:.3f}"
"""
    env = dict(os.environ)
    env["FALCATA_DEBUG"] = "diag"
    res = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    code_lines = [line for line in res.stderr.splitlines() if "codes for gradients" in line]
    assert len(code_lines) == 2, code_lines


def test_count_hist_set_weight_and_clear_mid_training():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(2500, 6))
    y = (X[:, 0] - 0.5 * X[:, 1] > 0.2).astype(float)
    new_y = 1.0 - y
    w = rng.uniform(0.5, 2.0, size=len(y))
    params = {
        "objective": "binary",
        "boosting": "rf",
        "bagging_freq": 1,
        "bagging_fraction": 0.7,
        "device_type": "cuda",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "seed": 3,
        "verbosity": -1,
    }

    ds = flc.Dataset(X, y)
    booster = flc.Booster(params, ds)
    for i in range(6):
        if i == 2:
            ds.set_weight(w)
        elif i == 4:
            ds.set_weight(None)
            ds.set_label(new_y)
        booster.update()
    got = booster.predict(X, start_iteration=4)

    ds_ref = flc.Dataset(X, new_y)
    ref = flc.Booster(params, ds_ref)
    for _ in range(6):
        ref.update()
    expected = ref.predict(X, start_iteration=4)
    np.testing.assert_array_equal(got, expected)
