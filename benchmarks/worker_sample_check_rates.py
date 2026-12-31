#!/usr/bin/env python
"""False alarm rate, detection rate and cost of the distributed row-order warning.

Dataset construction compares the machines' samples of every feature and warns when they differ strongly
(src/io/worker_sample_check.cpp). This script plays the machines as threads of one process
(tests/python_package_test/fake_cluster.py) and measures

* the false alarm rate on shuffled rows: the issue's data and columns of every kind (continuous, heavy tailed,
  ties, sparse, missing values, constant), 2 to 8 machines, many seeds;
* the detection rate on the five row orders of GitHub issue 1441 (shuffled, sorted by a noise feature, partly
  sorted by an informative feature, sorted by the target, sorted by an informative feature);
* the time of the comparison against the time of the whole dataset construction.

Run `python benchmarks/worker_sample_check_rates.py --help`; results are printed as JSON.
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "python_package_test"))
import fake_cluster  # noqa: E402

import falcata as flc  # noqa: E402

NAMES = ["x0", "x1", "x2", "x3"]
MARK = "Shuffle the rows"
ORDERS = [
    "shuffled",
    "sorted by a noise feature",
    "partly sorted by an informative feature",
    "sorted by the target",
    "sorted by an informative feature",
]


def issue_data(rng, num_rows):
    X = rng.standard_normal((num_rows, 4))
    y = np.sin(3 * X[:, 0]) + X[:, 1] + 0.5 * X[:, 0] * X[:, 2] + 0.3 * rng.standard_normal(num_rows)
    return X, y


def issue_orders(rng, X, y):
    return {
        ORDERS[0]: rng.permutation(len(y)),
        ORDERS[1]: np.argsort(X[:, 3]),
        ORDERS[2]: np.argsort(X[:, 0] + rng.standard_normal(len(y))),
        ORDERS[3]: np.argsort(y),
        ORDERS[4]: np.argsort(X[:, 0]),
    }


def feature_mix(rng, num_rows):
    normal = rng.standard_normal(num_rows)
    sparse = np.where(rng.random(num_rows) < 0.9, 0.0, rng.standard_normal(num_rows))
    missing = np.where(rng.random(num_rows) < 0.1, np.nan, rng.standard_normal(num_rows))
    return np.column_stack(
        [
            normal,
            rng.random(num_rows),
            rng.lognormal(0.0, 2.0, num_rows),
            rng.standard_cauchy(num_rows),
            rng.integers(0, 2, num_rows).astype(float),
            rng.integers(0, 5, num_rows).astype(float),
            np.round(normal, 1),
            sparse,
            missing,
            np.full(num_rows, 3.0),
        ]
    )


def construct(X, y, order, num_machines, feature_name, params=None):
    """(warning texts, construction seconds and comparison seconds per machine)."""
    parts = fake_cluster.split_rows(order, num_machines)
    full = {"verbose": 0, "num_threads": 1, "max_bin": 255, **(params or {})}

    def work(rank):
        rows = parts[rank]
        start = time.perf_counter()
        flc.Dataset(X[rows], label=y[rows], feature_name=feature_name, params=full).construct()
        return time.perf_counter() - start

    seconds, messages = fake_cluster.run_machines(num_machines, work)
    return [m for m in messages if MARK in m], seconds


def warned(messages, num_machines):
    assert len(messages) in (0, num_machines), messages
    return bool(messages)


def named_features(messages):
    return {f"feature {index}" for index in re.findall(r"feature (\d+) '", messages[0])} if messages else set()


def false_alarms(machines, seeds, rows):
    result = {}
    for m in machines:
        alarms = 0
        total = 0
        for scenario in ("issue data", "feature mix"):
            for seed in range(seeds):
                rng = np.random.default_rng(10_000 + seed)
                if scenario == "issue data":
                    X, y = issue_data(rng, rows)
                    names = NAMES
                else:
                    X = feature_mix(rng, rows)
                    y = rng.standard_normal(rows)
                    names = "auto"
                messages, _ = construct(X, y, rng.permutation(rows), m, names)
                alarms += warned(messages, m)
                total += 1
        result[m] = {"alarms": alarms, "datasets": total}
    return result


def detections(machines, seeds, rows):
    result = {}
    for m in machines:
        for order_name in ORDERS:
            hits = 0
            features = Counter()
            for seed in range(seeds):
                rng = np.random.default_rng(seed)
                X, y = issue_data(rng, rows)
                messages, _ = construct(X, y, issue_orders(rng, X, y)[order_name], m, NAMES)
                if warned(messages, m):
                    hits += 1
                    features.update(named_features(messages))
            result[f"{m} machines, {order_name}"] = {"warned": hits, "datasets": seeds, "named": dict(features)}
    return result


def timing(machines, rows_per_machine, num_features, repeats):
    """Wall time of the comparison (without the exchange) against construction time, from its debug line.

    Under load from other jobs wall times are noisy: construct_cpu_s is the CPU time of the construction.
    """
    runs = []
    for _ in range(repeats):
        rng = np.random.default_rng(0)
        total_rows = rows_per_machine * machines
        X = rng.standard_normal((total_rows, num_features))
        y = rng.standard_normal(total_rows)
        parts = fake_cluster.split_rows(rng.permutation(total_rows), machines)
        params = {"verbose": 2, "num_threads": 1, "max_bin": 255}

        def work(rank):
            rows = parts[rank]
            start = time.perf_counter()
            cpu_start = time.thread_time()
            flc.Dataset(X[rows], label=y[rows], params=params).construct()
            return time.perf_counter() - start, time.thread_time() - cpu_start

        results, messages = fake_cluster.run_machines(machines, work)
        found = (re.search(r"Compared the samples.*: (\d+\.\d+) s of computation", message) for message in messages)
        compared = [float(match.group(1)) for match in found if match]
        runs.append(
            {
                "construct_s": max(wall for wall, _ in results),
                "construct_cpu_s": max(cpu for _, cpu in results),
                "compare_s": max(compared),
                "percent": 100 * max(compared) / max(wall for wall, _ in results),
            }
        )
    return {"machines": machines, "rows_per_machine": rows_per_machine, "features": num_features, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machines", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--rows", type=int, default=20000, help="training rows of the issue's setup")
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--part", choices=["false-alarm", "detection", "timing", "all"], default="all")
    parser.add_argument("--timing-rows", type=int, nargs="+", default=[20000, 250000], help="rows per machine")
    parser.add_argument("--timing-features", type=int, nargs="+", default=[100, 2000])
    parser.add_argument("--timing-repeats", type=int, default=3)
    args = parser.parse_args()
    out = {}
    if args.part in ("false-alarm", "all"):
        out["false_alarms"] = false_alarms(sorted(set(args.machines + [8])), args.seeds, args.rows)
    if args.part in ("detection", "all"):
        out["detections"] = detections(args.machines, args.seeds, args.rows)
    if args.part in ("timing", "all"):
        out["timing"] = [
            timing(m, rows, f, args.timing_repeats)
            for m in args.machines
            for rows in args.timing_rows
            for f in args.timing_features
        ]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
