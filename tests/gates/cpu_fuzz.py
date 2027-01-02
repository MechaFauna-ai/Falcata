"""CPU config x shape training fuzzer for CI and nightly verification.

Samples random (dataset shape, dtype, NaN fraction, sparsity, categoricals,
row weights) x (objective, boosting type, tree shape, linear_tree,
use_quantized_grad, missing-value mode, row/col-wise histogram mode)
combinations and verifies each one in an isolated child process:

  1. clean completion: no crash, abort, hang, or unexpected error;
  2. emission contract: 0 < num_trees <= rounds * per_iter and whole
     iterations only;
  3. finite predictions (normal and raw_score) plus valid in-range leaf
     indices (pred_leaf);
  4. bit-exact serialization round-trip via model_to_string() and FALB binary
     save_model(..., format="falb");
  5. bit-exact determinism when retrained with deterministic=True;
  6. leaf integrity: no empty leaves in grown trees, unit-hessian leaf counts
     respect min_data_in_leaf, and linear trees never fit linear coefficients
     on leaves below min_data_in_leaf.

Every failure prints a self-contained JSON repro command.

Usage:
  python tests/gates/cpu_fuzz.py [--seconds 60] [--seed N]
  python tests/gates/cpu_fuzz.py --spec '<json>'
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time

# High-value regression specs always replayed first before randomized draws.
CPU_CORPUS = [
    # Issue #1548: linear_tree + use_quantized_grad + Poisson(1) row weights
    {
        "n": 1000,
        "m": 10,
        "dtype": "float64",
        "num_cat_features": 0,
        "cat_cards": [],
        "max_cat_threshold": 32,
        "nan_frac": 0.0,
        "sparsity": 0.0,
        "use_missing": True,
        "zero_as_missing": False,
        "int_lo": -6,
        "int_hi": 7,
        "objective": "regression",
        "num_class": None,
        "boosting_type": "gbdt",
        "weight_mode": "poisson",
        "linear_tree": True,
        "linear_lambda": 0.01,
        "use_quantized_grad": True,
        "num_grad_quant_bins": 8,
        "tree_learner_mode": "auto",
        "num_leaves": 31,
        "max_depth": -1,
        "min_data_in_leaf": 20,
        "max_bin": 255,
        "feature_fraction": 1.0,
        "bagging_fraction": 1.0,
        "bagging_freq": 0,
        "learning_rate": 0.1,
        "rounds": 15,
        "data_seed": 14,
    },
    # Categoricals + NaNs + RF bagging
    {
        "n": 800,
        "m": 12,
        "dtype": "float64",
        "num_cat_features": 3,
        "cat_cards": [12, 64, 200],
        "max_cat_threshold": 32,
        "nan_frac": 0.2,
        "sparsity": 0.5,
        "use_missing": True,
        "zero_as_missing": False,
        "int_lo": -6,
        "int_hi": 7,
        "objective": "binary",
        "num_class": None,
        "boosting_type": "rf",
        "weight_mode": "none",
        "linear_tree": False,
        "linear_lambda": 0.01,
        "use_quantized_grad": False,
        "num_grad_quant_bins": 0,
        "tree_learner_mode": "auto",
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": 10,
        "max_bin": 63,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "learning_rate": 1.0,
        "rounds": 8,
        "data_seed": 101,
    },
    # Wide max_bin=511 + sparse + zero_as_missing
    {
        "n": 1200,
        "m": 20,
        "dtype": "float32",
        "num_cat_features": 0,
        "cat_cards": [],
        "max_cat_threshold": 32,
        "nan_frac": 0.1,
        "sparsity": 0.85,
        "use_missing": True,
        "zero_as_missing": True,
        "int_lo": -6,
        "int_hi": 7,
        "objective": "regression",
        "num_class": None,
        "boosting_type": "gbdt",
        "weight_mode": "uniform",
        "linear_tree": False,
        "linear_lambda": 0.01,
        "use_quantized_grad": False,
        "num_grad_quant_bins": 0,
        "tree_learner_mode": "row",
        "num_leaves": 31,
        "max_depth": -1,
        "min_data_in_leaf": 5,
        "max_bin": 511,
        "feature_fraction": 0.8,
        "bagging_fraction": 1.0,
        "bagging_freq": 0,
        "learning_rate": 0.1,
        "rounds": 10,
        "data_seed": 202,
    },
    # Multiclass + quantized gradients + skewed weights
    {
        "n": 900,
        "m": 15,
        "dtype": "int16",
        "num_cat_features": 2,
        "cat_cards": [16, 80],
        "max_cat_threshold": 16,
        "nan_frac": 0.0,
        "sparsity": 0.0,
        "use_missing": True,
        "zero_as_missing": False,
        "int_lo": -6,
        "int_hi": 7,
        "objective": "multiclass",
        "num_class": 4,
        "boosting_type": "gbdt",
        "weight_mode": "skewed",
        "linear_tree": False,
        "linear_lambda": 0.01,
        "use_quantized_grad": True,
        "num_grad_quant_bins": 16,
        "tree_learner_mode": "col",
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 10,
        "max_bin": 63,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "learning_rate": 0.1,
        "rounds": 8,
        "data_seed": 303,
    },
    # DART + Huber + int8 categoricals
    {
        "n": 600,
        "m": 10,
        "dtype": "int8",
        "num_cat_features": 2,
        "cat_cards": [12, 100],
        "max_cat_threshold": 32,
        "nan_frac": 0.0,
        "sparsity": 0.0,
        "use_missing": False,
        "zero_as_missing": False,
        "int_lo": -6,
        "int_hi": 7,
        "objective": "huber",
        "num_class": None,
        "boosting_type": "dart",
        "weight_mode": "none",
        "linear_tree": False,
        "linear_lambda": 0.01,
        "use_quantized_grad": False,
        "num_grad_quant_bins": 0,
        "tree_learner_mode": "auto",
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 15,
        "max_bin": 31,
        "feature_fraction": 1.0,
        "bagging_fraction": 1.0,
        "bagging_freq": 0,
        "learning_rate": 0.15,
        "rounds": 10,
        "data_seed": 404,
    },
]


def sample_spec(rng):
    n = int(rng.choice([150, 400, 1000, 2500]))
    m = int(rng.choice([3, 10, 30, 60]))
    dtype = str(rng.choice(["float64", "float32", "int8", "int16"]))
    max_bin = int(rng.choice([5, 15, 63, 255, 511]))
    objective = str(rng.choice(["regression", "regression_l1", "huber", "binary", "multiclass"]))
    num_class = int(rng.integers(3, 7)) if objective == "multiclass" else None
    boosting_type = str(rng.choice(["gbdt", "gbdt", "gbdt", "rf", "dart"]))
    weight_mode = str(rng.choice(["none", "none", "uniform", "poisson", "skewed"]))
    linear_tree = bool(rng.random() < 0.22) and objective != "regression_l1"
    linear_lambda = float(rng.choice([0.01, 0.1, 1.0]))
    use_quantized_grad = bool(rng.random() < 0.30)
    num_grad_quant_bins = int(rng.choice([4, 8, 16, 32])) if use_quantized_grad else 0
    tree_learner_mode = str(rng.choice(["auto", "col", "row"]))

    max_cat = min(4, max(0, m - 1))
    num_cat = int(rng.choice([0, 0, 0, min(2, max_cat), max_cat])) if max_cat > 0 else 0
    max_card = 120 if dtype == "int8" else 250
    cat_cards = [int(c) for c in rng.choice([8, 24, 64, min(120, max_card), max_card], size=num_cat)] if num_cat else []

    use_missing = bool(rng.choice([True, True, False]))
    zero_as_missing = bool(rng.choice([False, False, True])) if (use_missing and not linear_tree) else False
    nan_frac = float(rng.choice([0.0, 0.0, 0.1, 0.35])) if dtype in ("float64", "float32") else 0.0
    sparsity = float(rng.choice([0.0, 0.0, 0.5, 0.85]))

    if boosting_type == "rf":
        bagging_fraction = float(rng.choice([0.6, 0.8]))
        bagging_freq = 1
        feature_fraction = float(rng.choice([0.6, 0.8]))
        learning_rate = 1.0
    else:
        bagging_fraction = float(rng.choice([1.0, 1.0, 0.7]))
        bagging_freq = 1 if bagging_fraction < 1.0 else 0
        feature_fraction = float(rng.choice([1.0, 1.0, 0.4, 0.7]))
        learning_rate = float(rng.choice([0.05, 0.1, 0.2]))

    min_data_in_leaf = int(rng.choice([1, 5, 20, 50]))
    if min_data_in_leaf * 3 > int(n * 0.8):
        min_data_in_leaf = max(1, int(n * 0.8) // 6)

    spec = {
        "n": n,
        "m": m,
        "dtype": dtype,
        "num_cat_features": num_cat,
        "cat_cards": cat_cards,
        "max_cat_threshold": int(rng.choice([8, 32, 64])),
        "nan_frac": nan_frac,
        "sparsity": sparsity,
        "use_missing": use_missing,
        "zero_as_missing": zero_as_missing,
        "int_lo": -6,
        "int_hi": 7,
        "objective": objective,
        "num_class": num_class,
        "boosting_type": boosting_type,
        "weight_mode": weight_mode,
        "linear_tree": linear_tree,
        "linear_lambda": linear_lambda,
        "use_quantized_grad": use_quantized_grad,
        "num_grad_quant_bins": num_grad_quant_bins,
        "tree_learner_mode": tree_learner_mode,
        "num_leaves": int(rng.choice([3, 7, 15, 31, 63])),
        "max_depth": int(rng.choice([-1, 3, 6, 10])),
        "min_data_in_leaf": min_data_in_leaf,
        "max_bin": max_bin,
        "feature_fraction": feature_fraction,
        "bagging_fraction": bagging_fraction,
        "bagging_freq": bagging_freq,
        "learning_rate": learning_rate,
        "rounds": int(rng.choice([3, 6, 12])),
        "data_seed": int(rng.integers(0, 2**31)),
    }

    # Cost guard: keep every individual trial fast on CI CPU runners.
    def est(s):
        linear_mult = max(1, s["m"] // 4) if s["linear_tree"] else 1
        return s["n"] * s["m"] * s["rounds"] * (s["num_class"] or 1) * linear_mult

    while est(spec) > 1.0e7 and spec["rounds"] > 3:
        spec["rounds"] = max(3, spec["rounds"] // 2)
    while est(spec) > 1.0e7 and spec["n"] > 400:
        spec["n"] = max(400, spec["n"] // 2)
    return spec


_WORKER_SOURCE = r"""
import hashlib
import json
import pathlib
import sys
import tempfile

import numpy as np
import falcata as flc


def parse_tree_blocks(model_str):
    trees = []
    cur = None
    for line in model_str.splitlines():
        if line.startswith("Tree="):
            if cur is not None:
                trees.append(cur)
            cur = {}
        elif cur is not None and "=" in line:
            k, v = line.split("=", 1)
            cur[k] = v
        elif line == "end of trees":
            if cur is not None:
                trees.append(cur)
                cur = None
            break
    return trees


def check_leaf_invariants(model_str, spec):
    min_data = spec["min_data_in_leaf"]
    strict_unit_hess = (
        spec["weight_mode"] in ("none", "uniform")
        and spec["objective"] in ("regression", "regression_l1", "huber")
        and not spec["use_quantized_grad"]
    )
    tree_num_leaves = []
    for idx, t in enumerate(parse_tree_blocks(model_str)):
        num_leaves = int(t.get("num_leaves", "1"))
        tree_num_leaves.append(num_leaves)
        if num_leaves <= 1:
            continue
        leaf_counts = [int(x) for x in t["leaf_count"].split()]
        assert len(leaf_counts) == num_leaves, f"tree {idx}: leaf_count len {len(leaf_counts)} != {num_leaves}"
        for li, cnt in enumerate(leaf_counts):
            assert cnt > 0, f"tree {idx} leaf {li}: empty leaf (leaf_count={cnt})"
            if strict_unit_hess:
                assert cnt >= min_data, (
                    f"tree {idx} leaf {li}: leaf_count={cnt} < min_data_in_leaf={min_data}"
                )
        if t.get("is_linear") == "1":
            # Guard the #1548 invariant: linear fits must not be created on leaves below min_data_in_leaf.
            assert "num_features" in t, f"tree {idx}: linear tree missing num_features field"
            leaf_num_feats = [int(x) for x in t["num_features"].split()]
            assert len(leaf_num_feats) == num_leaves, (
                f"tree {idx}: num_features len {len(leaf_num_feats)} != {num_leaves}"
            )
            for li, (cnt, nf) in enumerate(zip(leaf_counts, leaf_num_feats)):
                if nf > 0:
                    assert cnt >= min_data, (
                        f"tree {idx} linear leaf {li}: leaf_count={cnt} < min_data_in_leaf={min_data} "
                        f"with {nf} linear features"
                    )
    return tree_num_leaves


spec = json.loads(sys.argv[1])
rng = np.random.default_rng(spec["data_seed"])
n, m = spec["n"], spec["m"]

if spec["dtype"] in ("float64", "float32"):
    X = rng.standard_normal((n, m)).astype(spec["dtype"])
else:
    X = rng.integers(spec["int_lo"], spec["int_hi"], size=(n, m)).astype(spec["dtype"])

num_cat = spec.get("num_cat_features", 0)
cat_cards = list(spec.get("cat_cards", []))
if num_cat:
    if spec["dtype"] == "int8":
        cat_cards = [min(c, 120) for c in cat_cards]
    Xf_tmp = X.astype(np.float64) if spec["dtype"] != "float64" else X
    for j, card in enumerate(cat_cards):
        pj = 1.0 / np.arange(1, card + 1) ** 1.2
        Xf_tmp[:, j] = rng.choice(card, size=n, p=pj / pj.sum())
    X = Xf_tmp if spec["dtype"] == "float64" else Xf_tmp.astype(spec["dtype"])

Xf = X.astype(np.float64)
if spec["sparsity"] > 0:
    mask = rng.random((n, m)) < spec["sparsity"]
    Xf[mask] = 0.0
    X = Xf if spec["dtype"] == "float64" else Xf.astype(spec["dtype"])

w_lin = rng.standard_normal(m)
score = Xf @ w_lin
if spec["objective"] in ("regression", "regression_l1", "huber"):
    y = score + 0.3 * rng.standard_normal(n)
elif spec["objective"] == "binary":
    y = (score > np.median(score)).astype(np.float64)
else:
    y = (Xf @ rng.standard_normal((m, spec["num_class"]))).argmax(axis=1).astype(np.float64)

if spec["dtype"] in ("float64", "float32") and spec["nan_frac"] > 0:
    X = X.copy()
    X[rng.random((n, m)) < spec["nan_frac"]] = np.nan

k = int(n * 0.8)
w_mode = spec["weight_mode"]
if w_mode == "none":
    weights = None
elif w_mode == "uniform":
    weights = np.ones(k, dtype=np.float64)
elif w_mode == "poisson":
    weights = rng.poisson(1.0, size=k).astype(np.float64)
    if float(weights.sum()) <= 0.0:
        weights[0] = 1.0
elif w_mode == "skewed":
    weights = np.exp(rng.standard_normal(k) * 1.5)
else:
    raise ValueError(f"unknown weight_mode: {w_mode}")

p = {
    "objective": spec["objective"],
    "boosting_type": spec["boosting_type"],
    "num_leaves": spec["num_leaves"],
    "max_depth": spec["max_depth"],
    "min_data_in_leaf": spec["min_data_in_leaf"],
    "max_bin": spec["max_bin"],
    "feature_fraction": spec["feature_fraction"],
    "bagging_fraction": spec["bagging_fraction"],
    "bagging_freq": spec["bagging_freq"],
    "learning_rate": spec["learning_rate"],
    "use_missing": spec["use_missing"],
    "zero_as_missing": spec["zero_as_missing"],
    "max_cat_threshold": spec["max_cat_threshold"],
    "linear_tree": spec["linear_tree"],
    "linear_lambda": spec["linear_lambda"],
    "use_quantized_grad": spec["use_quantized_grad"],
    "device_type": "cpu",
    "deterministic": True,
    "num_threads": 2,
    "seed": 42,
    "verbose": -1,
    "metric": "None",
}
if spec["use_quantized_grad"] and spec.get("num_grad_quant_bins", 0) > 0:
    p["num_grad_quant_bins"] = spec["num_grad_quant_bins"]
if spec["objective"] == "multiclass":
    p["num_class"] = spec["num_class"]
if spec["tree_learner_mode"] == "col":
    p["force_col_wise"] = True
elif spec["tree_learner_mode"] == "row":
    p["force_row_wise"] = True

cat_features = list(range(num_cat)) if num_cat else "auto"

def train_once():
    ds = flc.Dataset(X[:k], label=y[:k], weight=weights, params=p, categorical_feature=cat_features)
    return flc.train(p, ds, num_boost_round=spec["rounds"])

bst1 = train_once()
model_str1 = bst1.model_to_string()

per_iter = spec["num_class"] or 1
expected = spec["rounds"] * per_iter
got = bst1.num_trees()
assert got <= expected, f"tree count {got} > {expected}"
assert got > 0 and got % per_iter == 0, f"tree count {got} is not a whole number of iterations (expected {expected})"

X_val = X[k:]
pred = bst1.predict(X_val)
pred_raw = bst1.predict(X_val, raw_score=True)
pred_leaf = np.asarray(bst1.predict(X_val, pred_leaf=True))
assert np.all(np.isfinite(pred)), "non-finite predictions"
assert np.all(np.isfinite(pred_raw)), "non-finite raw_score predictions"

# Leaf invariants and pred_leaf shape/range validation
tree_num_leaves = check_leaf_invariants(model_str1, spec)
assert len(tree_num_leaves) == got, f"parsed {len(tree_num_leaves)} trees != num_trees() {got}"
if got == 1 and pred_leaf.ndim == 1:
    pred_leaf = pred_leaf.reshape(-1, 1)
assert pred_leaf.shape == (len(X_val), got), f"pred_leaf shape {pred_leaf.shape} != ({len(X_val)}, {got})"
for ti, nl in enumerate(tree_num_leaves):
    col = pred_leaf[:, ti]
    assert int(col.min()) >= 0 and int(col.max()) < nl, (
        f"tree {ti}: pred_leaf out of range [0, {nl - 1}]: min={int(col.min())}, max={int(col.max())}"
    )

# Text serialization round-trip
pred_txt = flc.Booster(model_str=model_str1).predict(X_val)
assert np.array_equal(pred, pred_txt), "text round-trip prediction mismatch"

# FALB binary serialization round-trip
with tempfile.TemporaryDirectory() as td:
    falb_path = str(pathlib.Path(td) / "model.falb")
    bst1.save_model(falb_path, format="falb")
    pred_falb = flc.Booster(model_file=falb_path).predict(X_val)
    assert np.array_equal(pred, pred_falb), "FALB round-trip prediction mismatch"

# Bit-exact determinism check
bst2 = train_once()
model_str2 = bst2.model_to_string()
tree_str1 = model_str1.split("\nparameters:")[0]
tree_str2 = model_str2.split("\nparameters:")[0]
md5_1 = hashlib.md5(tree_str1.encode()).hexdigest()
md5_2 = hashlib.md5(tree_str2.encode()).hexdigest()
assert md5_1 == md5_2, f"CPU nondeterminism under deterministic=True: {md5_1} != {md5_2}"

print("OUT " + json.dumps({"trees": got, "md5": md5_1}))
"""


def run_spec(spec, timeout=120):
    env = dict(os.environ)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _WORKER_SOURCE, json.dumps(spec)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"error": f"CPU worker timed out after {timeout}s"}
    if proc.returncode != 0:
        detail = proc.stderr.strip()[-1000:] or proc.stdout.strip()[-1000:]
        return {"error": f"exit {proc.returncode}: {detail}"}
    for line in proc.stdout.splitlines():
        if line.startswith("OUT "):
            return json.loads(line[4:])
    return {"error": f"no output from worker: {proc.stdout[-300:]}"}


def main():
    ap = argparse.ArgumentParser(description="CPU config x shape training fuzzer")
    ap.add_argument("--seconds", type=float, default=60.0, help="Randomized fuzz budget in seconds")
    ap.add_argument("--seed", type=int, default=None, help="PRNG seed (defaults to UTC YYYYMMDD)")
    ap.add_argument("--spec", type=str, default=None, help="Run a single JSON spec (repro mode)")
    ap.add_argument("--skip-corpus", action="store_true", help="Skip built-in regression corpus")
    args = ap.parse_args()

    import numpy as np

    if args.spec:
        spec = json.loads(args.spec)
        res = run_spec(spec)
        if "error" in res:
            print(f"FAIL {res['error']}")
            print(f"repro: python tests/gates/cpu_fuzz.py --spec '{json.dumps(spec)}'")
            return 1
        print(f"PASS trees={res['trees']} md5={res['md5']}")
        return 0

    seed = args.seed if args.seed is not None else int(datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d"))
    rng = np.random.default_rng(seed)
    print(f"cpu_fuzz: seed={seed} budget={args.seconds}s", flush=True)

    failures = []
    tried = 0

    if not args.skip_corpus:
        for i, spec in enumerate(CPU_CORPUS):
            name = f"corpus[{i}]"
            res = run_spec(spec)
            tried += 1
            if "error" in res:
                failures.append((name, res["error"], spec))

    deadline = time.monotonic() + args.seconds
    while time.monotonic() < deadline:
        spec = sample_spec(rng)
        name = f"seed{seed}#{tried + 1}"
        res = run_spec(spec)
        tried += 1
        if "error" in res:
            failures.append((name, res["error"], spec))

    print(f"cpu_fuzz: {tried} specs tried, {len(failures)} failure(s)", flush=True)
    for name, err, spec in failures:
        print(f"\nFAIL [{name}] {err}\nrepro: python tests/gates/cpu_fuzz.py --spec '{json.dumps(spec)}'")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
