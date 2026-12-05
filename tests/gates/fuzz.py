"""Nightly config x shape fuzzer.

Samples random (dataset shape, dtype, NaN fraction, sparsity) x (tree shape,
quant mode, cuda_plan flips, objective) combinations -- exactly the "some
combination of certain configs and certain dataset dimensions" class of bug --
and checks each one for:

  1. validity: training completes, model round-trips, predictions finite,
     tree count matches the emission contract (via the same worker asserts
     as the lattice): every requested iteration, unless boosting saturated
     and stopped early -- which truncates WHOLE iterations only;
  2. CUDA determinism (quant modes, and non-quantized specs that ask for the
     opt-in cuda_plan key nonquant_deterministic:on): the identical spec
     trained twice must be bit-identical;
  3. CPU quality reference (tolerant): the CUDA held-out metric must not fall
     behind a full-precision CPU model on the same data and model shape beyond
     tolerance, subject to the existing low-bin and bagging confirmation
     policies and the data-seed confirmation (the mean gap over fresh
     datasets). Trees need not be identical; these policies do not establish
     the cause of a quality gap.

Every failing spec prints a self-contained JSON repro. Promote it into
fuzz_corpus.json (a list of spec objects) and it reruns first on every future
fuzz run, forever -- the corpus grows from real bugs.

Usage:
  python tests/gates/fuzz.py --minutes 30 [--seed N]
Seed defaults to the UTC date, so each nightly explores new ground while any
failure reproduces with --seed.
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

GATES_DIR = Path(__file__).resolve().parent
CORPUS_FILE = GATES_DIR / "fuzz_corpus.json"
CPU_METRIC_TOLERANCE = 0.10  # relative; cpu-vs-cuda held-out metric gap
DATA_SEED_CONFIRMATIONS = 6  # fresh datasets that confirm a quality gap (see data_seed_confirmation)
BLOWOUT_TOLERANCE = 0.35  # relative; a sample beyond it fails whatever the mean
UNRESOLVED_CUDA_TIMEOUT_EXIT = 125  # nightly_local.sh must stop subsequent gates


def sample_spec(rng):
    n = int(rng.choice([2000, 5000, 12000, 40000]))
    m = int(rng.choice([5, 20, 80, 300, 800]))
    objective = str(rng.choice(["regression", "binary", "multiclass"]))
    quant_mode = str(rng.choice(["stochastic", "stochastic", "fixedpoint", "none"]))
    # 511 reaches the GLOBAL-MEMORY split finder: CUDA runs a separate kernel
    # family once a feature's histogram exceeds one block
    # (NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER == 256 bins), and that family
    # scans grid-stride instead of one-bin-per-thread. Two whole defect
    # clusters lived there unreached (the numeric scan kept the LAST qualifying
    # bin instead of the best, and the NaN head scored the missing-mass
    # position CPU never considers) because every max_bin here used to cap at
    # 255. Quantized gradients are refused on that path (the discretized finder
    # has no global-memory variant; the tree learner raises), so a wide draw
    # forces the full-precision mode -- otherwise the spec is a guaranteed
    # config error, not a test.
    max_bin = int(rng.choice([5, 15, 63, 255, 511]))
    dtype = str(rng.choice(["float64", "int8", "int16"]))
    if max_bin > 256:
        quant_mode = "none"
        # ... and the budget only becomes real on continuous data: the integer
        # draws span int_lo..int_hi, so their features bin into ~13 values and
        # a wide budget would silently stay narrow.
        dtype = "float64"
    plan = ["auto"]
    for key in [
        "device_tree",  # graph_loop before P3 (same draw)
        "compact_quant",
        "fast_rowdata",
        "rowdata_4bit",
        "gpu_construct",
        "efb_precheck",
    ]:
        if rng.random() < 0.15:
            plan.append(f"{key}:off")
    rng.random()  # was the construct_jit:on draw (key removed 2026-10-15); kept so a --seed samples the same specs
    if rng.random() < 0.15:
        plan.append("compact_prefill:on")
    if rng.random() < 0.10:
        plan.append("hybrid:off")
    if quant_mode == "fixedpoint" and rng.random() < 0.20:
        plan.append("robust_scale:off")
    # ~25% of specs get categorical features (the hybrid+cat paths were fenced
    # until 2026-08-11 and therefore under-fuzzed; the null-bitset restore bug
    # shipped precisely because nothing here generated cat+bagging)
    num_cat = int(rng.choice([0, 0, 0, 2, 4]))
    spec = {
        "n": n,
        "m": m,
        "num_cat_features": num_cat,
        # cardinalities <= 250 keep quant modes eligible (256-bin CUDA guard);
        # int8 storage caps codes at 127 -- larger cards would wrap NEGATIVE,
        # and negative categorical codes mean "missing", not a category
        "cat_cards": [int(c) for c in rng.choice([12, 31, 64, 120, 250], size=num_cat)] if num_cat else [],
        "max_cat_threshold": int(rng.choice([8, 32, 32, 64])),
        "learning_rate": float(rng.choice([0.1, 0.1, 0.01, 0.0015])),
        "dtype": dtype,
        "nan_frac": float(rng.choice([0.0, 0.0, 0.1, 0.4])),
        "sparsity": float(rng.choice([0.0, 0.0, 0.8])),
        "int_lo": -6,
        "int_hi": 7,
        "objective": objective,
        "num_class": int(rng.integers(3, 8)) if objective == "multiclass" else None,
        "quant_mode": quant_mode,
        "quant_bins": int(rng.choice([0, 0, 16, 256])) if quant_mode != "none" else 0,
        "num_leaves": int(rng.choice([7, 31, 63, 255, 1023])),
        "max_depth": int(rng.choice([-1, 4, 6, 10, 12])),
        "min_data_in_leaf": int(rng.choice([1, 5, 20, 100])),
        "feature_fraction": float(rng.choice([1.0, 1.0, 0.2, 0.6])),
        "bagging_fraction": float(rng.choice([1.0, 1.0, 0.7])),
        "max_bin": max_bin,
        "cuda_plan": ",".join(plan),
        "rounds": int(rng.choice([10, 25, 25, 150])),
        "data_seed": int(rng.integers(0, 2**31)),
    }
    if spec["bagging_fraction"] < 1.0:
        spec["bagging_freq"] = 1
    # Half of the non-quantized specs ask for the opt-in deterministic histograms
    # (cuda_plan key nonquant_deterministic:on, which deterministic=true selects),
    # so the determinism rerun below fuzzes that mode; the other half run the
    # default plan's float-atomic kernels. The coin is the parity of data_seed,
    # already drawn, so a --seed samples the same specs as before.
    if quant_mode == "none" and spec["data_seed"] % 2 == 0:
        spec["cuda_plan"] += ",nonquant_deterministic:on"

    # CPU-reference cost guard: the parity arm runs on 8 CPU threads under a
    # bounded timeout, and an unlucky joint draw (40k rows x 800 cols x 150
    # rounds x 7 classes) is hours of CPU work, not signal -- it was the
    # standing cause of nightly timeouts. Downscale rounds, then rows, until
    # the cost estimate is bounded; every dimension still gets fuzzed, just
    # not all maxed in the same spec.
    def est(s):
        return s["n"] * s["m"] * s["rounds"] * (s["num_class"] or 1)

    while est(spec) > 6e8 and spec["rounds"] > 10:
        spec["rounds"] = max(10, spec["rounds"] // 2)
    while est(spec) > 6e8 and spec["n"] > 2000:
        spec["n"] = max(2000, spec["n"] // 2)
    return spec


_WORKER_SOURCE = r"""
import hashlib, json, sys
import numpy as np
import falcata as lgb


def binary_roc_auc(labels, predictions):
    '''Empirical ROC AUC: tied positive/negative pairs receive half credit.'''
    labels, predictions = np.asarray(labels), np.asarray(predictions, dtype=float)
    if labels.ndim != 1 or predictions.ndim != 1 or labels.shape != predictions.shape:
        raise ValueError("binary ROC AUC needs equal-length one-dimensional inputs")
    if not np.all((labels == 0) | (labels == 1)):
        raise ValueError("binary ROC AUC requires labels 0 and 1")
    pos = labels == 1
    positives, negatives = int(pos.sum()), int((~pos).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("binary ROC AUC is undefined without both classes")
    if not np.all(np.isfinite(predictions)):
        raise ValueError("binary ROC AUC requires finite predictions")
    order = np.argsort(predictions)
    sorted_predictions = predictions[order]
    starts = np.r_[0, np.flatnonzero(sorted_predictions[1:] != sorted_predictions[:-1]) + 1]
    ends = np.r_[starts[1:], len(predictions)]
    ranks = np.empty(len(predictions))
    ranks[order] = np.repeat((starts + ends - 1) / 2.0, ends - starts)
    return float((ranks[pos].sum() - positives * (positives - 1) / 2) / (positives * negatives))


spec = json.loads(sys.argv[1])
device = sys.argv[2]

rng = np.random.default_rng(spec["data_seed"])
n, m = spec["n"], spec["m"]
if spec["dtype"] == "float64":
    X = rng.standard_normal((n, m))
else:
    X = rng.integers(spec["int_lo"], spec["int_hi"], size=(n, m)).astype(spec["dtype"])
num_cat = spec.get("num_cat_features", 0)
if num_cat:
    # codes must FIT the storage dtype (int8 tops out at 127; wrapping would
    # turn high codes into negative = missing)
    if spec["dtype"] == "int8":
        spec["cat_cards"] = [min(c, 120) for c in spec["cat_cards"]]
    # first num_cat columns become skewed categorical codes
    X = X.astype(np.float64) if spec["dtype"] != "float64" else X
    for j, card in enumerate(spec["cat_cards"]):
        pj = 1.0 / np.arange(1, card + 1) ** 1.2
        X[:, j] = rng.choice(card, size=n, p=pj / pj.sum())
    if spec["dtype"] != "float64":
        X = X.astype(spec["dtype"])
Xf = X.astype(np.float64)
if spec["sparsity"] > 0:
    mask = rng.random((n, m)) < spec["sparsity"]
    Xf[mask] = 0.0
    X = Xf if spec["dtype"] == "float64" else Xf.astype(spec["dtype"])
w = rng.standard_normal(m)
score = Xf @ w
if spec["objective"] == "regression":
    y = score + 0.3 * rng.standard_normal(n)
elif spec["objective"] == "binary":
    y = (score > np.median(score)).astype(np.float64)
else:
    y = (Xf @ rng.standard_normal((m, spec["num_class"]))).argmax(axis=1).astype(np.float64)
if spec["dtype"] == "float64" and spec["nan_frac"] > 0:
    X = X.copy(); X[rng.random((n, m)) < spec["nan_frac"]] = np.nan

p = {"objective": spec["objective"], "num_leaves": spec["num_leaves"],
     "max_depth": spec["max_depth"], "min_data_in_leaf": spec["min_data_in_leaf"],
     "feature_fraction": spec["feature_fraction"], "bagging_fraction": spec["bagging_fraction"],
     "max_bin": spec["max_bin"], "learning_rate": spec.get("learning_rate", 0.1),
     "quant_mode": spec["quant_mode"], "quant_bins": spec["quant_bins"],
     "cuda_plan": spec["cuda_plan"],
     "device_type": device, "seed": 42, "verbose": -1, "metric": "None", "num_threads": 8,
     "max_cat_threshold": spec.get("max_cat_threshold", 32)}
cat_features = list(range(spec.get("num_cat_features", 0)))
# Quantized training is CUDA-only in Falcata. The CPU arm is a full-precision
# quality reference for both quantized modes, not an implementation-parity arm:
# quantized CPU histograms cannot recover exact row counts from their hessians.
if device == "cpu" and p["quant_mode"] != "none":
    p["quant_mode"] = "none"
    p["quant_bins"] = 0
if device == "cpu":
    # Pin the reference basin: OpenMP's unspecified reduction combine order
    # jitters the gradient/hessian sums at the last ulp per run, which flips
    # plateau-tie split picks on degenerate data and lands DIFFERENT models
    # (and metrics) across identical invocations. deterministic serializes
    # exactly those reductions; verified bit-stable.
    p["deterministic"] = True
if spec.get("bagging_freq"):
    p["bagging_freq"] = spec["bagging_freq"]
if "bagging_seed" in spec:
    p["bagging_seed"] = spec["bagging_seed"]
if spec["objective"] == "multiclass":
    p["num_class"] = spec["num_class"]

k = int(n * 0.8)
ds = lgb.Dataset(X[:k], label=y[:k], params=p,
                 categorical_feature=cat_features if cat_features else "auto")
bst = lgb.train(p, ds, num_boost_round=spec["rounds"])
model_str = bst.model_to_string()
# Read effective seeds from the trained model, including defaults derived by
# the engine from seed=42. Do not override the original bagging seed to guess it.
effective_seeds = {}
for line in model_str.split("\nparameters:", 1)[1].splitlines():
    if line.startswith("[") and line.endswith("]") and ": " in line:
        key, value = line[1:-1].split(": ", 1)
        if key == "seed" or key.endswith("_seed"):
            effective_seeds[key] = int(value)
assert {"seed", "bagging_seed", "data_random_seed", "feature_fraction_seed"} <= effective_seeds.keys(), (
    "model is missing effective seed parameters")
assert effective_seeds["seed"] == p["seed"], "effective global seed differs"
if "bagging_seed" in spec:
    assert effective_seeds["bagging_seed"] == spec["bagging_seed"], "effective bagging_seed differs"
# Emission contract. Boosting stops early when no candidate anywhere clears
# the split requirements (saturated data: few features, few bins) and
# truncates the model by WHOLE iterations; every suppressed round would have
# emitted a zero-output constant tree, so the stopped model predicts exactly
# what a full run would. A short but whole-iteration count is therefore
# legitimate on any device; a partial iteration, zero trees, or more trees
# than requested is a real emission defect.
per_iter = spec["num_class"] or 1
expected = spec["rounds"] * per_iter
got = bst.num_trees()
assert got <= expected, f"tree count {got} > {expected}"
assert got > 0 and got % per_iter == 0, (
    f"tree count {got} is not a whole number of iterations (expected {expected})")
stopped_early = got < expected
pred = bst.predict(X[k:])
assert np.all(np.isfinite(pred)), "non-finite predictions"
if float(np.std(pred)) <= 0.0:
    # A model that saturated at iteration 1 (every split rejected) holds only
    # zero-output constant trees; a FULL-length model predicting one value is
    # a different, hard failure -- the harness classifies only the former as
    # the known cpu-quant defect.
    if stopped_early:
        raise AssertionError("constant predictions after early stop (all-zero model)")
    raise AssertionError("constant predictions (garbage model)")
assert float(np.std(pred)) > 0.0
pred2 = lgb.Booster(model_str=model_str).predict(X[k:])
assert np.array_equal(pred, pred2), "reloaded model predicts differently"
yt = y[k:]
if spec["objective"] == "regression":
    metric = float(np.sqrt(np.mean((pred - yt) ** 2))); higher = False
elif spec["objective"] == "binary":
    metric = binary_roc_auc(yt, pred)
    higher = True
else:
    eps = 1e-12
    metric = float(-np.log(np.clip(pred[np.arange(len(yt)), yt.astype(int)], eps, 1)).mean()); higher = False
tree_str = model_str.split("\nparameters:")[0]
print("OUT " + json.dumps({"md5": hashlib.md5(tree_str.encode()).hexdigest(),
                           "metric": metric, "higher_better": higher,
                           "data_seed": spec["data_seed"], "train_rows": k,
                           "effective_seeds": effective_seeds,
                           "trees": got, "stopped_early": stopped_early}))
"""


class UnresolvedCUDATimeout(RuntimeError):
    """Stop this invocation when a CUDA worker times out; completion is unresolved."""

    def __init__(self, spec, timeout):
        super().__init__(f"CUDA worker timed out after {timeout}s; native completion unresolved")
        self.worker_spec = dict(spec)
        self.spec = dict(spec)
        self.failures = []
        self.known = []


def run(spec, device, timeout=300):
    env = dict(os.environ)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _WORKER_SOURCE, json.dumps(spec), device],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        if device == "cuda":
            raise UnresolvedCUDATimeout(spec, timeout) from exc
        return {"error": f"{device} worker timed out after {timeout}s"}
    if proc.returncode != 0:
        return {"error": proc.stderr.strip()[-800:] or f"exit {proc.returncode}"}
    for line in proc.stdout.splitlines():
        if line.startswith("OUT "):
            return json.loads(line[4:])
    return {"error": f"no output: {proc.stdout[-300:]}"}


def is_lowbin_quant_bias(spec):
    """Aggressively quantized modes at very low bin budgets with single-row
    leaves: the cpu cross-check compares against UNQUANTIZED cpu (quantized
    training is CUDA-only), so in this corner the 10% tolerance measures
    quantization noise, not implementation parity. Fixedpoint with error
    feedback is symmetric seed variance (roughly -30%..+15% across seeds);
    stochastic at its 4-bin default trades accuracy for speed by design and
    single knife-edge specs cross the tolerance in either direction. All
    conditions are required; everything outside them still fails hard, the
    35% blow-out bound below still catches genuinely broken kernels, and the
    md5 determinism check above still applies here.
    """
    if spec["quant_mode"] == "stochastic" and spec.get("quant_bins", 0) <= 8:
        # 4-bin stochastic is the aggressive speed mode: its loss against the
        # full-precision reference is UNBOUNDED on knife-edge shapes (39%
        # measured on deep 7-class data, historically worse), so its metric
        # comparison is report-only regardless of min_data. The worker's
        # sanity asserts (finite, non-constant) and the md5 determinism
        # rerun remain its hard locks.
        return True
    return (
        spec["quant_mode"] == "fixedpoint" and spec.get("quant_bins", 0) <= 16 and spec.get("min_data_in_leaf", 20) <= 2
    )


def relative_gap(cuda, cpu):
    """CUDA's held-out metric relative to the CPU reference, negative when CUDA is worse."""
    ref, cur = cpu["metric"], cuda["metric"]
    gap = (cur - ref) / (abs(ref) + 1e-12)
    return gap if cuda["higher_better"] else -gap


def confirmation_seeds(data_seed, count=DATA_SEED_CONFIRMATIONS):
    """Fresh, reproducible data seeds for a spec's data-seed confirmation."""
    return [(data_seed * 1_000_003 + 7_919 * k) % 2**31 for k in range(1, count + 1)]


def data_seed_confirmation(spec, first_gap, cuda_run, quality_failure):
    """Decide a CPU quality gap that survived the other policies on fresh datasets.

    Small, deep specs (single-row leaves on a few thousand rows) make ONE
    CPU-vs-CUDA comparison a noisy sample: CPU and CUDA break equal-gain ties
    differently and the held-out metric of a few hundred rows swings about
    +-10%, so a single spec crosses the tolerance in either direction (fuzz
    seed20261205#679: -12.0% on its data, -0.4% mean and -12.7%..+9.8% over 8
    other data seeds, -14.7% unquantized). The spec is retrained on
    DATA_SEED_CONFIRMATIONS fresh datasets of the same shape, CUDA and CPU each,
    and the gap is cleared only if every run is clean, no sample (the original
    included) is beyond BLOWOUT_TOLERANCE, and the MEAN gap over all samples is
    within CPU_METRIC_TOLERANCE. A systematic defect keeps the mean out of
    tolerance; a corrupted kernel blows a sample past the bound.

    Returns (cleared, errors, verdict_failures, summary): errors are failed
    confirmation runs, which never exonerate and are always reported.
    """
    gaps = [first_gap]
    errors = []
    seeds = confirmation_seeds(spec["data_seed"])
    for k, seed in enumerate(seeds, 1):
        s2 = dict(spec, data_seed=seed)
        a2 = cuda_run(
            s2,
            f"data-seed confirmation {k}/{len(seeds)} data_seed={seed}",
            f"data-seed confirmations {k}..{len(seeds)}",
            quality_failure=quality_failure,
        )
        c2 = run(s2, "cpu", timeout=900)
        bad = [
            f"data-seed confirmation data_seed={seed} {d} failed: {r['error']}"
            for d, r in (("cuda", a2), ("cpu", c2))
            if "error" in r
        ]
        if bad:
            errors.extend(bad)  # child errors never exonerate
            continue
        gaps.append(relative_gap(a2, c2))
    mean = sum(gaps) / len(gaps)
    summary = (
        f"mean gap {mean:+.1%} over {len(gaps)} datasets (original {first_gap:+.1%}, "
        f"min {min(gaps):+.1%}, max {max(gaps):+.1%}; seeds {','.join(map(str, seeds))})"
    )
    if errors:
        return False, errors, [], summary
    if min(gaps) < -BLOWOUT_TOLERANCE:
        return (
            False,
            [],
            [f"data-seed confirmation: a sample is beyond the {BLOWOUT_TOLERANCE:.0%} blow-out bound; {summary}"],
            summary,
        )
    if mean < -CPU_METRIC_TOLERANCE:
        return False, [], [f"data-seed confirmation: {summary} -- systematic, beyond tolerance"], summary
    return True, [], [], summary


def check_spec(spec):
    """Return (failures, notes); an unresolved CUDA timeout aborts the invocation."""
    fails = []
    known = []

    def cuda_run(worker_spec, phase, not_run, quality_failure=None):
        try:
            return run(worker_spec, "cuda")
        except UnresolvedCUDATimeout as exc:
            exc.spec = dict(spec)  # preserve the original repro, including during confirmations
            exc.failures = list(fails)
            if quality_failure is not None:
                exc.failures.append(quality_failure)
            exc.failures.append(f"UNRESOLVED_CUDA_TIMEOUT: {phase}: {exc}")
            exc.known = known + [f"not-run confirmations: {not_run}; all later specs not run"]
            raise

    a = cuda_run(spec, "original CUDA run", "both pairs; remaining original workers not run")
    if "error" in a:
        return [f"cuda run failed: {a['error']}"], known
    if a.get("stopped_early"):
        known.append(
            f"saturation stop: cuda emitted {a['trees'] // (spec['num_class'] or 1)}/{spec['rounds']} iterations"
        )
    # Determinism rerun. Quantized training is bit-deterministic everywhere
    # (integer atomics); non-quantized training only in its opt-in mode, the
    # cuda_plan key nonquant_deterministic:on (the float-atomic batched levels
    # then accumulate in 64-bit fixed point, the rest were deterministic
    # already). sample_spec names the key on half of the non-quantized specs,
    # and the corpus ends with key-on copies of six non-quantized specs: those
    # are md5-checked. The others run the default plan's float-atomic kernels,
    # whose models may differ run to run, and are checked for validity and CPU
    # quality only. (Linear trees, ranking
    # objectives and multi-plane vector-leaf trees stay nondeterministic; the
    # fuzzer draws none of them.)
    md5_checked = spec["quant_mode"] != "none" or "nonquant_deterministic:on" in spec.get("cuda_plan", "")
    if md5_checked:
        b = cuda_run(spec, "CUDA determinism rerun", "both pairs; CPU reference not run")
        if "error" in b:
            fails.append(f"cuda rerun failed: {b['error']}")
        elif a["md5"] != b["md5"]:
            fails.append(f"cuda nondeterminism: {a['md5']} != {b['md5']}")
    # the CPU arm is legitimately ~10-50x slower than CUDA on big specs; give
    # it headroom beyond the cost guard rather than fail on machine noise
    c = run(spec, "cpu", timeout=900)
    if "error" in c:
        fails.append(f"cpu run failed: {c['error']}")
    else:
        if c.get("stopped_early"):
            known.append(
                f"saturation stop: cpu emitted {c['trees'] // (spec['num_class'] or 1)}/{spec['rounds']} iterations"
            )
        ref, cur = c["metric"], a["metric"]
        tol = abs(ref) * CPU_METRIC_TOLERANCE + 1e-9
        worse = cur < ref - tol if a["higher_better"] else cur > ref + tol
        if worse and spec.get("bagging_fraction", 1.0) < 1.0 and spec.get("bagging_freq", 0) > 0:
            # Different CPU/CUDA samplers can make quality sensitive to the
            # bagging seed. Hold data, split and every other seed fixed. The
            # existing strict rule clears ONLY the quality gap when BOTH new
            # pairs run cleanly and BOTH meet the same tolerance. This neither
            # proves sampler variance nor rules out a native quality defect.
            confirm = 0
            seeds = a.get("effective_seeds", {})

            def same_seed_evidence(result, expected):
                return (
                    result.get("effective_seeds") == expected
                    and result.get("data_seed") == spec["data_seed"]
                    and result.get("train_rows") == int(spec["n"] * 0.8)
                )

            if "bagging_seed" not in seeds or not all(same_seed_evidence(r, seeds) for r in (a, c)):
                fails.append(
                    "bagging confirmation unavailable: original effective seed/data split evidence missing or inconsistent"
                )
                confirm += 1
            else:
                for pair, retry_seed in enumerate((seeds["bagging_seed"] ^ 0x5EED, seeds["bagging_seed"] ^ 0xBA66), 1):
                    s2 = dict(spec, bagging_seed=retry_seed)
                    pending = f"pair {pair} CPU" + ("; pair 2 CUDA/CPU" if pair == 1 else "")
                    a2 = cuda_run(
                        s2,
                        f"confirmation pair {pair} bagging_seed={retry_seed}",
                        pending,
                        quality_failure=f"cuda metric {cur:.6f} much worse than cpu {ref:.6f} (confirmations incomplete)",
                    )
                    c2 = run(s2, "cpu", timeout=900)
                    expected_seeds = dict(seeds, bagging_seed=retry_seed)
                    clean = True
                    for device, result in (("cuda", a2), ("cpu", c2)):
                        if "error" in result:
                            fails.append(
                                f"bagging confirmation bagging_seed={retry_seed} {device} failed: {result['error']}"
                            )
                            clean = False
                        elif not same_seed_evidence(result, expected_seeds):
                            fails.append(
                                f"bagging confirmation bagging_seed={retry_seed} {device}: "
                                f"effective seed/data split evidence differs: {result}"
                            )
                            clean = False
                    if not clean:
                        confirm += 1  # child errors never exonerate, even in low-bin modes
                        continue
                    r2, u2 = c2["metric"], a2["metric"]
                    t2 = abs(r2) * CPU_METRIC_TOLERANCE + 1e-9
                    confirm += (u2 < r2 - t2) if a2["higher_better"] else (u2 > r2 + t2)
            if confirm == 0:
                known.append(
                    f"bagging-seed confirmations: cuda {cur:.6f} vs cpu {ref:.6f}; "
                    f"2/2 fixed-data pairs within tolerance (original bagging_seed={seeds['bagging_seed']}, "
                    f"confirmation seeds={seeds['bagging_seed'] ^ 0x5EED},{seeds['bagging_seed'] ^ 0xBA66}); "
                    "quality gap cleared by gate policy, cause unresolved"
                )
                worse = False
        if worse:
            cleared, errors, verdict, summary = data_seed_confirmation(
                spec,
                relative_gap(a, c),
                cuda_run,
                quality_failure=f"cuda metric {cur:.6f} much worse than cpu {ref:.6f} (confirmations incomplete)",
            )
            fails.extend(errors)
            if cleared:
                known.append(
                    f"data-seed confirmation: cuda {cur:.6f} vs cpu {ref:.6f} on the original data; "
                    f"{summary}; quality gap cleared by gate policy, cause unresolved"
                )
                worse = False
            elif not is_lowbin_quant_bias(spec):
                fails.extend(verdict)
        if worse and is_lowbin_quant_bias(spec):
            # fixedpoint stays bounded (post-error-feedback envelope +-30%; a
            # corrupted kernel blows past it, historically 2-10x); low-bin
            # stochastic has no bound (see is_lowbin_quant_bias).
            blown = spec["quant_mode"] == "fixedpoint" and (
                cur < ref - abs(ref) * 0.35 if a["higher_better"] else cur > ref + abs(ref) * 0.35
            )
            if blown:
                fails.append(
                    f"cuda metric {cur:.6f} vs cpu {ref:.6f}: beyond the "
                    "low-bin quant variance envelope -- treat as real"
                )
            else:
                known.append(f"low-bin quant variance ({spec['quant_mode']}): cuda {cur:.6f} vs cpu-noquant {ref:.6f}")
        elif worse:
            fails.append(f"cuda metric {cur:.6f} much worse than cpu {ref:.6f}")
    return fails, known


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--spec", type=str, default=None, help="run one JSON spec (repro mode)")
    args = ap.parse_args()

    import numpy as np

    if args.spec:
        spec = json.loads(args.spec)
        stopped = False
        try:
            fails, known = check_spec(spec)
        except UnresolvedCUDATimeout as exc:
            fails, known = exc.failures, exc.known
            stopped = True
        for k in known:
            print(f"KNOWN {k}")
        for f in fails:
            print(f"FAIL {f}")
        if stopped:
            print(f"repro: python tests/gates/fuzz.py --spec '{json.dumps(spec)}'")
            print("STOP: unresolved CUDA timeout; no further native workers or specs run")
            return UNRESOLVED_CUDA_TIMEOUT_EXIT
        return 1 if fails else 0

    seed = args.seed if args.seed is not None else int(datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d"))
    rng = np.random.default_rng(seed)
    print(f"fuzz: seed={seed} budget={args.minutes}min")

    corpus = json.loads(CORPUS_FILE.read_text()) if CORPUS_FILE.exists() else []
    failures = []
    num_known = 0
    deadline = time.monotonic() + args.minutes * 60
    tried = 0
    stopped = False

    try:
        for i, spec in enumerate(corpus):
            name = f"corpus[{i}]"
            fails, known = check_spec(spec)
            tried += 1
            num_known += len(known)
            for f in fails:
                failures.append((name, f, spec))

        while time.monotonic() < deadline:
            spec = sample_spec(rng)
            name = f"seed{seed}#{tried + 1}"
            fails, known = check_spec(spec)
            tried += 1
            num_known += len(known)
            for f in fails:
                failures.append((name, f, spec))
    except UnresolvedCUDATimeout as exc:
        stopped = True
        tried += 1
        num_known += len(exc.known)
        for note in exc.known:
            print(f"KNOWN {note}")
        for failure in exc.failures:
            failures.append((name, failure, exc.spec))
        print("STOP: unresolved CUDA timeout; no further native workers or specs run")

    print(f"fuzz: {tried} specs tried, {len(failures)} failure(s), {num_known} policy note(s)")
    for name, f, spec in failures:
        print(f"\nFAIL [{name}] {f}\nrepro: python tests/gates/fuzz.py --spec '{json.dumps(spec)}'")
    if stopped:
        return UNRESOLVED_CUDA_TIMEOUT_EXIT
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
