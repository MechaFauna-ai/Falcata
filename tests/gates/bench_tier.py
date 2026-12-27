"""Nightly full-scale perf tier: real-dataset timed cells.

The per-commit lattice cannot resolve single-digit-percent perf regressions
(1-second cells, +/-10% noise). This tier trains REAL bench-cache datasets at
full benchmark scale, 3 repeats, median construct/train/predict per cell -- enough
resolution for the ~2%-class regressions that so far only same-session A/B
caught (e.g. the colcap non-quant regression, fixed in 35a7e683, whose shape
is the numerai-nonquant-fp32 cell here).

Emits the lattice_results.json schema so perf_gate.py consumes it unchanged:
  python tests/gates/bench_tier.py --out bench_results.json
  python tests/gates/perf_gate.py --results bench_results.json \
      --baseline-file ~/.cache/falcata-gates/bench_baseline.json \
      --warn-pct 4 --fail-pct 8 --record

perf_gate.py judges each phase on its own and re-measures a regressed bench/*
cell with --only <cell id>.
"""

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

# Machine-local bench data. The directory keeps its pre-rename name because it
# holds ~105GB of cached datasets; override to point elsewhere.
from saved_dataset import check_loaded_h60, frozen_h60

CACHE = Path(os.environ.get("FALCATA_BENCH_CACHE", "bench-cache"))
REPEATS = 3
# Fast cells get more repeats. The tier's shortest cell (year-shallow, ~0.39s)
# has historically ranged -4% to +8% around its own median at three repeats --
# the same width as the perf gate's fail threshold, so it fired on its own
# upper tail and taught readers to ignore the gate. Every cell's tail reaches
# ~8%; the short ones just get there often. Median over more samples narrows
# that: int(3.0 / 0.4) + 1 gives eight repeats, costing about 3.2 seconds.
MEASURE_BUDGET_SEC = 3.0
MAX_REPEATS = 15
# Prediction is timed on the first PREDICT_ROWS training rows (enough that the
# shortest cell predicts for tens of milliseconds), copied out once before
# timing so that page faults on the memory-mapped Numerai matrix stay out of it.
# The h60 cell loads a saved binary dataset, which has no raw rows to predict
# on, so it times construction and training only.
PREDICT_ROWS = 400_000
# Bump when the timed operations or sample selection change.
TIMING_PROTOCOL = 1

BASE = {
    "device_type": "cuda",
    "seed": 42,
    "verbose": -1,
    "metric": "None",
    "num_threads": 32,
}

# (cell id, dataset, params). numerai-nonquant-fp32 is the colcap-regression
# shape (low-bin many-column, ff<1, fp32, no quant); covtype-deep-quant is the
# historical headline cell; numerai-example-quant is the compact-quant winner.
CELLS = [
    (
        "bench/covtype-deep-quant",
        "covtype",
        {
            "objective": "multiclass",
            "num_class": 7,
            "learning_rate": 0.1,
            "num_leaves": 1023,
            "max_depth": 10,
            "max_bin": 255,
            "lambda_l2": 1.0,
            "use_quantized_grad": True,
        },
        100,
    ),
    (
        "bench/covtype-shallow-nonquant",
        "covtype",
        {
            "objective": "multiclass",
            "num_class": 7,
            "learning_rate": 0.1,
            "num_leaves": 63,
            "max_depth": 6,
            "max_bin": 255,
            "lambda_l2": 1.0,
        },
        100,
    ),
    (
        "bench/year-shallow-fp32",
        "year",
        {
            "objective": "regression",
            "learning_rate": 0.1,
            "num_leaves": 63,
            "max_depth": 6,
            "max_bin": 255,
            "cuda_precision": "fp32",
        },
        100,
    ),
    (
        "bench/numerai-example-quant",
        "numerai",
        {
            "objective": "regression",
            "learning_rate": 0.01,
            "num_leaves": 32,
            "max_depth": 5,
            "max_bin": 255,
            "feature_fraction": 0.1,
            "use_quantized_grad": True,
        },
        100,
    ),
    (
        "bench/numerai-nonquant-fp32",
        "numerai",
        {
            "objective": "regression",
            "learning_rate": 0.01,
            "num_leaves": 32,
            "max_depth": 5,
            "max_bin": 255,
            "feature_fraction": 0.1,
            "cuda_precision": "fp32",
        },
        100,
    ),
    # The production h60 sweep shape: sparse-encoded columns concentrated in
    # one EFB bundle + feature_fraction < 1 + deep wide trees. This is the
    # shape where the packed split read silently un-shipped itself (21358be8,
    # -27% trees/s, fixed 12701bf5) and NO bench cell showed it -- the cache's
    # numerai sample does not reproduce the sparse-bundle structure, so this
    # cell trains the explicitly frozen full-scale binary dataset. It is the
    # absolute-throughput trend complement to sparse_column_view.py's
    # packed-vs-gather ratio assertion.
    (
        "bench/numerai-h60-sparse",
        "numerai-h60",
        {
            "objective": "regression",
            "learning_rate": 0.003375,
            "num_leaves": 250,
            "max_depth": 12,
            "min_data_in_leaf": 40_000,
            "feature_fraction": 0.15,
            "max_bin": 5,
        },
        60,
    ),
]


def load(dataset):
    import numpy as np

    d = CACHE / dataset
    if dataset == "numerai":
        meta = json.load(open(d / "meta.json"))
        n, m, tr = meta["n_rows"], meta["n_features"], meta["train_end"]
        X = np.memmap(d / "X.i8.mem", dtype=np.int8, mode="r", shape=(n, m))[:tr]
        y = np.load(d / "y.npy")[:tr]
    else:
        X, y = np.load(d / "X_train.npy"), np.load(d / "y_train.npy")
    return X, y


def input_identity(dataset):
    names = ("meta.json", "X.i8.mem", "y.npy") if dataset == "numerai" else ("X_train.npy", "y_train.npy")
    files = []
    for name in names:
        path = (CACHE / dataset / name).resolve()
        info = path.stat()
        files.append((str(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return files


def timing_profile(inputs, params, rounds):
    definition = [TIMING_PROTOCOL, PREDICT_ROWS, REPEATS, MAX_REPEATS, MEASURE_BUDGET_SEC, params, rounds, inputs]
    return hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()


def run_h60_cell(cid, params, rounds):
    """Time the explicitly frozen h60 binary and finite target at full scale."""
    import falcata as lgb

    frozen = frozen_h60()
    path = frozen["path"]
    p = {**BASE, **params, **frozen["params"]}
    cs, ts = [], []
    for _ in range(REPEATS):
        t0 = time.monotonic()
        ds = lgb.Dataset(str(path), params=p)
        ds.construct()
        check_loaded_h60(ds, frozen)
        ds.set_label(frozen["y"])
        t1 = time.monotonic()
        bst = lgb.train(p, ds, num_boost_round=rounds)
        t2 = time.monotonic()
        actual_trees = bst.num_trees()
        if actual_trees != rounds:
            raise RuntimeError(f"Expected {rounds} trees, got {actual_trees}")
        cs.append(t1 - t0)
        ts.append(t2 - t1)
        del bst, ds
    return {
        "id": cid,
        "ok": True,
        "dataset": path.name,
        "input_manifest_sha256": frozen["manifest_sha256"],
        "timing_profile": timing_profile(frozen["manifest_sha256"], p, rounds),
        "construct_sec": round(statistics.median(cs), 4),
        "train_sec": round(statistics.median(ts), 4),
    }


def run_cell(cid, dataset, params, rounds):
    import numpy as np

    import falcata as lgb

    if dataset == "numerai-h60":
        return run_h60_cell(cid, params, rounds)
    inputs = input_identity(dataset)
    X, y = load(dataset)
    X_predict = np.array(X[:PREDICT_ROWS], order="C", copy=True)
    p = {**BASE, **params}
    cs, ts, ps = [], [], []
    repeats = REPEATS
    for attempt in range(MAX_REPEATS):
        t0 = time.monotonic()
        ds = lgb.Dataset(X, label=y, params=p)
        ds.construct()
        t1 = time.monotonic()
        bst = lgb.train(p, ds, num_boost_round=rounds)
        t2 = time.monotonic()
        expected_trees = rounds * p.get("num_class", 1)
        actual_trees = bst.num_trees()
        if actual_trees != expected_trees:
            raise RuntimeError(f"Expected {expected_trees} trees, got {actual_trees}")
        t3 = time.monotonic()
        bst.predict(X_predict)
        t4 = time.monotonic()
        cs.append(t1 - t0)
        ts.append(t2 - t1)
        ps.append(t4 - t3)
        del bst, ds
        if attempt == 0:
            # Budget the repeats off the first one: long cells stay at three.
            # Prediction is left out so construct and train keep their repeat count.
            per_run = max(t2 - t0, 1e-6)
            repeats = max(REPEATS, min(MAX_REPEATS, int(MEASURE_BUDGET_SEC / per_run) + 1))
        if attempt + 1 >= repeats:
            break
    if input_identity(dataset) != inputs:
        raise RuntimeError("benchmark inputs changed during measurement")
    return {
        "id": cid,
        "ok": True,
        "timing_profile": timing_profile(inputs, p, rounds),
        "construct_sec": round(statistics.median(cs), 4),
        "train_sec": round(statistics.median(ts), 4),
        "predict_sec": round(statistics.median(ps), 4),
    }


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "bench_results.json"))
    ap.add_argument(
        "--only",
        nargs="+",
        metavar="CELL_ID",
        choices=[cell[0] for cell in CELLS],
        help="run only these cells (perf_gate.py re-measures a regressed cell this way)",
    )
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)

    from perf_gate import quiet_look

    results = {}
    t0 = time.monotonic()
    # perf_gate.py voids these timings only for a disturbance that touches this window.
    quiet = quiet_look()
    started = time.time()
    for cid, dataset, params, rounds in CELLS:
        if args.only and cid not in args.only:
            continue
        if dataset != "numerai-h60" and not (CACHE / dataset).exists():
            print(f"skip {cid}: cache missing {CACHE / dataset}")
            continue
        try:
            r = run_cell(cid, dataset, params, rounds)
        except Exception as e:  # noqa: BLE001 - report and continue; gate decides
            r = {"id": cid, "ok": False, "error": f"{type(e).__name__}: {e}"}
        results[cid] = r
        print(r)
    timing = {"start": started, "end": time.time(), "quiet_at_start": quiet}
    Path(args.out).write_text(
        json.dumps(
            {"results": results, "elapsed_sec": round(time.monotonic() - t0, 1), "timing": timing},
            indent=1,
        )
    )
    print(f"-> {args.out}")
    return 0 if all(r.get("ok") for r in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
