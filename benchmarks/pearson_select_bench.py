"""Time the pooled Pearson selectors against the squared-error ones, on one synthetic out-of-fold matrix.

    python benchmarks/pearson_select_bench.py --rows 2000000 --models 30

The candidates mix a shared error with independent errors. Held-out correlations are printed for each method to show
what it does on this data; they are not evidence that one selector is better in general.
"""

import argparse
import os
import time

import numpy as np

import falcata as flc


def main():
    """Interleave the methods, and print the median and range of the times."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=2_000_000)
    parser.add_argument("--models", type=int, default=30)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    y = rng.normal(size=args.rows)
    shared = rng.normal(size=args.rows)
    oof = np.empty((args.rows, args.models))
    for j in range(args.models):
        strength, own = rng.uniform(0.02, 0.06), rng.uniform(0.3, 1.5)
        oof[:, j] = strength * y + 0.5 * shared + own * rng.normal(size=args.rows)
    fold_ids = np.arange(args.rows) % (args.folds + 1)
    test = fold_ids == args.folds  # rows no selector sees
    x_test, y_test = oof[test], y[test]
    oof, y, fold_ids = oof[~test], y[~test], fold_ids[~test]

    grid = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    methods = {
        "best": {},
        "top_k": {},
        "nn_ridge": {"alphas": [0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0]},
        "pearson_best": {},
        "pearson_top_k": {},
        "pearson_blend": {"alphas": grid},
    }
    methods = {
        name: kwargs
        for name, kwargs in methods.items()
        if name in flc.ensemble._SELECT_MERGE_METHOD_MAP or hasattr(flc.ensemble, "_PEARSON_METHOD_MAP")
    }
    print(f"load before: {os.getloadavg()}, rows {len(y)}, models {args.models}, folds {args.folds}")
    seconds = {name: [] for name in methods}
    results = {}
    for _ in range(args.repeats):
        for name, kwargs in methods.items():
            start = time.perf_counter()
            results[name] = flc.select_ensemble_weights(
                oof, y, task="regression", method=name, fold_ids=fold_ids, num_threads=args.threads, **kwargs
            )
            seconds[name].append(time.perf_counter() - start)
    print(f"load after: {os.getloadavg()}")
    for name, times in seconds.items():
        result = results[name]
        r = np.corrcoef(x_test @ result.weights, y_test)[0, 1]
        print(
            f"{name:14s} median {np.median(times):7.3f} s (range {min(times):.3f} to {max(times):.3f}), "
            f"{result.n_selected:3d} selected, alpha {result.alpha}, correlation on unseen rows {r:.5f}"
        )


if __name__ == "__main__":
    main()
