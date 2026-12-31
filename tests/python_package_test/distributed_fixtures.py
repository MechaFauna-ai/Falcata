# coding: utf-8
"""Data of the distributed row-order tests and of benchmarks/worker_sample_check_rates.py.

The data and the row orders are those of GitHub issue 1441: 4 standard normal features, the target
sin(3 * x0) + x1 + 0.5 * x0 * x2 plus noise of 0.3, and five orders of the training rows.
"""

import numpy as np

NAMES = ["x0", "x1", "x2", "x3"]
SHUFFLED = "shuffled"
ORDERS = [
    SHUFFLED,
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
    """The five orders of the training rows, by name."""
    return {
        ORDERS[0]: rng.permutation(len(y)),
        ORDERS[1]: np.argsort(X[:, 3]),
        ORDERS[2]: np.argsort(X[:, 0] + rng.standard_normal(len(y))),
        ORDERS[3]: np.argsort(y),
        ORDERS[4]: np.argsort(X[:, 0]),
    }


def feature_mix(rng, num_rows):
    """Columns of every kind that a sample can show: continuous, heavy tails, ties, sparse, missing, constant."""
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
