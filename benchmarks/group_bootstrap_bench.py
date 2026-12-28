"""Time and peak memory of falcata.paired_group_bootstrap on a synthetic grouped table.

One process measures one configuration, so that the peak resident memory belongs to it. ``--device numpy`` is a plain
NumPy version of the same calculation (draws as group counts, then products with the per-group sums) for comparison.
"""

import argparse
import json
import statistics
import time

import numpy as np

import falcata as flc


def make_table(num_rows, num_groups, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.concatenate([np.arange(num_groups), rng.integers(0, num_groups, num_rows - num_groups)])
    rng.shuffle(groups)
    y = rng.normal(size=num_groups)[groups] + rng.normal(size=num_rows)
    pred_a = 0.3 * y + rng.normal(size=num_groups)[groups] + rng.normal(size=num_rows)
    pred_b = 0.9 * pred_a + 0.1 * (0.3 * y + 1.4 * rng.normal(size=num_rows))
    return y, pred_a, pred_b, groups, rng.exponential(size=num_rows)


def numpy_bootstrap(y, pred_a, pred_b, groups, weight, metric, num_replicates):
    num_groups = groups.max() + 1
    if metric == "rmse":
        columns = [weight, weight * (pred_a - y) ** 2, weight * (pred_b - y) ** 2]
    else:
        y, a, b = (v - np.average(v, weights=weight) for v in (y, pred_a, pred_b))
        columns = [weight * c for c in (1.0, y, a, b, y * y, a * a, b * b, y * a, y * b)]
    sums = np.column_stack([np.bincount(groups, c, num_groups) for c in columns])
    rng = np.random.default_rng(0)
    diffs = np.empty(num_replicates)
    for r in range(num_replicates):
        s = np.bincount(rng.integers(0, num_groups, num_groups), minlength=num_groups) @ sums
        if metric == "rmse":
            diffs[r] = np.sqrt(s[2] / s[0]) - np.sqrt(s[1] / s[0])
        else:
            w, sy, sa, sb, yy, aa, bb, ya, yb = s
            vy = yy - sy * sy / w
            diffs[r] = (yb - sy * sb / w) / np.sqrt(vy * (bb - sb * sb / w))
            diffs[r] -= (ya - sy * sa / w) / np.sqrt(vy * (aa - sa * sa / w))
    return diffs.std(ddof=1)


def peak_memory_kb(reset=False):
    """Peak resident memory of this process, in kB, optionally forgetting earlier peaks first (Linux only)."""
    if reset:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("VmHWM"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=3_000_000)
    parser.add_argument("--groups", type=int, default=610_000)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--metric", default="pearson")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda", "numpy"])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    table = make_table(args.rows, args.groups)
    before = peak_memory_kb(reset=True)
    seconds = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        if args.device == "numpy":
            error = numpy_bootstrap(*table, args.metric, args.replicates)
        else:
            error = flc.paired_group_bootstrap(
                *table[:4],
                sample_weight=table[4],
                metric=args.metric,
                num_replicates=args.replicates,
                device=args.device,
            ).standard_error
        seconds.append(time.perf_counter() - start)
    after = peak_memory_kb()
    print(
        json.dumps(
            {
                **vars(args),
                "standard_error": error,
                "first_s": round(seconds[0], 4),
                "median_s": round(statistics.median(seconds), 4),
                "min_s": round(min(seconds), 4),
                "max_s": round(max(seconds), 4),
                "inputs_mb": round(sum(c.nbytes for c in table) / 2**20),
                "extra_peak_mb": round((after - before) / 1024),
            }
        )
    )


if __name__ == "__main__":
    main()
